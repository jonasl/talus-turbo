#!/usr/bin/env python3
"""Shared benchmark transport, universal client-side SSE timing, and legacy /completion depth bench.

Every OpenAI-compatible chat request goes through `chat_post_ttft()` (or `post_ttft("/v1/chat/completions", ...)`),
which measures unified client-side SSE metrics identically across all engines (Talus, gufo, llama.cpp, vLLM,
SGLang, Ollama, OpenAI, etc.) without depending on engine-specific `timings` semantics:

  r["_client"]:
    ttft_ms            client wall time from request send to first non-empty token delta (ms)
    decode_ms          client wall time from first non-empty delta to last non-empty delta (ms)
    wall_ms            total client wall time from request send to stream end (ms)
    prompt_tokens      usage.prompt_tokens (fallback: timings.prompt_n + timings.cache_n)
    cached_tokens      usage.prompt_tokens_details.cached_tokens (fallback: timings.cache_n)
    completion_tokens  usage.completion_tokens (fallback: timings.predicted_n, then delta count)
    decode_tokens      max(completion_tokens - 1, 0) -- tokens generated during decode_ms
    tg_tps             decode_tokens / (decode_ms / 1000) -- client inter-token decode throughput
    itl_ms             decode_ms / decode_tokens -- client mean inter-token latency
    pp_tps             prompt_tokens / (ttft_ms / 1000) -- client effective prompt throughput
    e2e_tps            completion_tokens / (wall_ms / 1000) -- client end-to-end throughput

Server-reported `timings` (when present) are preserved verbatim in `r["_server"]` and `r["timings"]`
for diagnostics (draft acceptance, internal prompt_ms/predicted_ms, vision_ms, cache_n) without
biasing cross-engine comparisons.
"""
import glob, json, os, subprocess, sys, threading, time, urllib.error, urllib.request


def _normalize_url(u):
    u = (u or "http://127.0.0.1:8000").strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


URL = _normalize_url(
    os.environ.get("BENCH_URL")
    or os.environ.get("TALUS_URL")
    or os.environ.get("OPENAI_BASE_URL")
    or os.environ.get("GLM_URL")
    or "http://127.0.0.1:8000"
)


def _load_api_key():
    k = (
        os.environ.get("BENCH_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("STRATA_API_KEY")
        or os.environ.get("TALUS_API_KEY")
        or ""
    )
    if k:
        return k.strip()
    kf = os.environ.get("TALUS_API_KEY_FILE", "")
    if kf and os.path.exists(os.path.expanduser(kf)):
        return open(os.path.expanduser(kf)).read().strip()
    return "none"


KEY = _load_api_key()
NPRED = int(os.environ.get("NPRED", "128"))

LEGACY_OFFSETS = (0, 100000, 200000, 300000)

_CAP_LOCK = threading.Lock()
_MODEL_CACHE = {}       # url -> (model_id_or_None, raw_model_obj_or_None)
_STRIP_KEYS = {}        # url -> set of rejected optional keys (e.g. "cache_prompt", "chat_template_kwargs")


def _headers(accept="application/json"):
    h = {"Content-Type": "application/json", "Accept": accept}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    return h


def discover_model(url=None):
    """Return (model_id, model_meta) from env override or GET /v1/models (cached per URL)."""
    u = _normalize_url(url or URL)
    override = (os.environ.get("BENCH_MODEL") or os.environ.get("TALUS_MODEL") or "").strip()
    with _CAP_LOCK:
        if u in _MODEL_CACHE:
            mid, meta = _MODEL_CACHE[u]
            return (override or mid), meta
    mid, meta = None, None
    try:
        req = urllib.request.Request(u + "/v1/models", headers=_headers())
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.load(resp)
        items = data.get("data") if isinstance(data, dict) else None
        if isinstance(items, list) and items:
            first = items[0]
            if isinstance(first, dict):
                mid = first.get("id")
                meta = first
    except Exception:
        pass
    with _CAP_LOCK:
        _MODEL_CACHE[u] = (mid, meta)
    return (override or mid), meta


def model_supports_vision(url=None):
    """Return False if /v1/models explicitly advertises no image input modality; True otherwise."""
    _, meta = discover_model(url)
    if isinstance(meta, dict):
        arch = meta.get("architecture")
        if isinstance(arch, dict):
            mods = arch.get("input_modalities")
            if isinstance(mods, list) and mods:
                return "image" in mods
    return True


def _offs(lst):
    v = [int(x) for x in lst.replace(" ", "").split(",") if x]
    return [o for o in dict.fromkeys(v) if o > 0]


def depth_offsets(depth=None):
    """Non-zero corpus offsets of env DEPTH_OFFSETS for DEPTH (offset 0 is always the first sample).
    Spec "LIST[;MIN:LIST ...]": LIST for every depth, MIN:LIST for depths >= MIN (largest MIN <= depth wins)."""
    spec = os.environ.get("DEPTH_OFFSETS", "0")
    groups = [g.strip() for g in spec.split(";") if g.strip()] or ["0"]
    base, by_min = groups[0], []
    for g in groups[1:]:
        lo, lst = g.split(":", 1)
        by_min.append((int(lo), lst))
    if depth is not None:
        for lo, lst in sorted(by_min):
            if depth >= lo:
                base = lst
    return _offs(base)


def mp_order(depths):
    """(depth, offset) of the extra samples: legacy offsets first, then additional offsets."""
    plan = [(d, o) for d in depths for o in depth_offsets(d)]
    return [x for x in plan if x[1] in LEGACY_OFFSETS] + [x for x in plan if x[1] not in LEGACY_OFFSETS]


def _robust(v):
    """Median, IQR % and MAD % of the median (inclusive quartiles) of per-prompt values."""
    import statistics
    med = statistics.median(v)
    q = statistics.quantiles(v, n=4, method="inclusive") if len(v) >= 2 else [med, med, med]
    mad = statistics.median([abs(x - med) for x in v])
    return (
        round(med, 2),
        round((q[2] - q[0]) / med * 100, 1) if med else None,
        round(mad / med * 100, 1) if med else None,
    )


def mp_aggregate(samples):
    """Per nominal depth: token-weighted client decode tok/s and prompt tok/s across all prompts,
    plus median / IQR % / MAD % / min / max, 4-prompt subset, and optional server-reported aggregates."""
    by = {}
    for x in samples:
        by.setdefault(x["depth_nominal"], []).append(x)

    def tot_tg(xs):
        # Prefer exact decode_tokens / decode_ms when recorded (unified client SSE timing).
        exact = [x for x in xs if x.get("decode_tokens") and x.get("decode_ms")]
        if len(exact) == len(xs) and exact:
            dt = sum(x["decode_tokens"] for x in exact)
            dms = sum(x["decode_ms"] for x in exact)
            return round(dt / (dms / 1000.0), 2) if dms > 0 else None
        ok = [x for x in xs if x.get("tg_tps") and x.get("tg_n")]
        if not ok:
            return None
        return round(sum(x["tg_n"] for x in ok) / sum(x["tg_n"] / x["tg_tps"] for x in ok), 2)

    def tot_pp(xs):
        exact = [x for x in xs if x.get("depth") and x.get("ttft_ms")]
        if len(exact) == len(xs) and exact:
            pn = sum(x["depth"] for x in exact)
            pms = sum(x["ttft_ms"] for x in exact)
            return round(pn / (pms / 1000.0), 1) if pms > 0 else None
        pp = [x for x in xs if x.get("pp_tps") and x.get("depth")]
        if not pp:
            return None
        pn = sum(x["depth"] for x in pp)
        psec = sum(x["depth"] / x["pp_tps"] for x in pp)
        return round(pn / psec, 1) if psec > 0 else None

    out = []
    for d, xs in by.items():
        ok = [x for x in xs if x.get("tg_tps") and x.get("tg_n")]
        if not ok:
            continue
        tn = sum(x["tg_n"] for x in ok)
        dn = [x.get("draft_n") for x in ok]
        da = [x.get("draft_accepted") for x in ok]
        each = [x["tg_tps"] for x in ok]
        med, iqr, mad = _robust(each)
        pp_each = [x["pp_tps"] for x in ok if x.get("pp_tps")]
        pp_med = _robust(pp_each)[0] if pp_each else None
        ttft_med, ttft_p95 = ttft_stats([x.get("ttft_ms") for x in ok])
        srv_pp_list = [x for x in ok if x.get("srv_pp_tps") and x.get("depth")]
        srv_pp = (
            round(
                sum(x["depth"] for x in srv_pp_list)
                / sum(x["depth"] / x["srv_pp_tps"] for x in srv_pp_list),
                1,
            )
            if srv_pp_list
            else None
        )
        srv_tg_list = [x for x in ok if x.get("srv_tg_tps") and x.get("tg_n")]
        srv_tg = (
            round(
                sum(x["tg_n"] for x in srv_tg_list)
                / sum(x["tg_n"] / x["srv_tg_tps"] for x in srv_tg_list),
                2,
            )
            if srv_tg_list
            else None
        )
        leg = [x for x in ok if x.get("offset") in LEGACY_OFFSETS]
        out.append({
            "depth_nominal": d,
            "n_prompts": len(ok),
            "offsets": [x["offset"] for x in ok],
            "depth": round(sum(x["depth"] for x in ok) / len(ok)),
            "tg_tps": tot_tg(ok),
            "tg_n": tn,
            "pp_tps": tot_pp(ok),
            "pp_tps_med": pp_med,
            "ttft_med_ms": ttft_med,
            "ttft_p95_ms": ttft_p95,
            "srv_pp_tps": srv_pp,
            "srv_tg_tps": srv_tg,
            "draft_n": sum(dn) if None not in dn else None,
            "draft_accepted": sum(da) if None not in da else None,
            "tg_tps_each": each,
            "tg_tps_med": med,
            "tg_tps_iqr_pct": iqr,
            "tg_tps_mad_pct": mad,
            "tg_tps_min": min(each),
            "tg_tps_max": max(each),
            "tg_tps_4p": tot_tg(leg) if len({x["offset"] for x in leg}) == len(LEGACY_OFFSETS) else None,
        })
    return out


def corpus():
    # Deterministic mix of real code and prose, same every run.
    fs = sorted(glob.glob("/usr/lib/python3.*/[a-m]*.py"))
    return "\n\n".join(open(f, errors="ignore").read() for f in fs)


def post(path, body, timeout=1800, url=None):
    u = _normalize_url(url or URL)
    req = urllib.request.Request(u + path, data=json.dumps(body).encode(), headers=_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


STREAM = os.environ.get("TTFT_STREAM", "1") != "0"
_NO_STREAM_TIMINGS = set()


def _extract_server_metrics(raw_timings, usage):
    """Extract server-reported metrics strictly from server-provided `timings`/`usage.timings`."""
    t = raw_timings if isinstance(raw_timings, dict) else {}
    ut = (usage.get("timings") if isinstance(usage, dict) else None) or {}
    pn = t.get("predicted_n")
    pms = t.get("predicted_ms")
    prn = t.get("prompt_n")
    prms = t.get("prompt_ms")
    srv_tg = t.get("predicted_per_second")
    if srv_tg is None and pn and pms:
        srv_tg = round(pn / pms * 1000.0, 2)
    elif srv_tg is not None:
        srv_tg = round(float(srv_tg), 2)
    srv_pp = t.get("prompt_per_second")
    if srv_pp is None and prn and prms:
        srv_pp = round(prn / prms * 1000.0, 1)
    elif srv_pp is not None:
        srv_pp = round(float(srv_pp), 1)
    return {
        "has_timings": bool(t),
        "prompt_n": prn,
        "cache_n": t.get("cache_n"),
        "prompt_ms": None if prms is None else round(float(prms), 1),
        "pp_tps": srv_pp,
        "predicted_n": pn,
        "predicted_ms": None if pms is None else round(float(pms), 1),
        "tg_tps": srv_tg,
        "draft_n": t.get("draft_n"),
        "draft_accepted": t.get("draft_n_accepted"),
        "vision_ms": ut.get("vision_ms", t.get("vision_ms")),
        "vision_prep_ms": ut.get("vision_prep_ms", t.get("vision_prep_ms")),
    }


def _build_client_metrics(usage, raw_timings, ttft_ms, decode_ms, wall_ms, n_deltas):
    """Build unified client-side SSE timing metrics, identical on every OpenAI-compatible server."""
    u = usage if isinstance(usage, dict) else {}
    t = raw_timings if isinstance(raw_timings, dict) else {}

    prompt_tokens = u.get("prompt_tokens")
    if prompt_tokens is None and t.get("prompt_n") is not None:
        prompt_tokens = (t.get("prompt_n") or 0) + (t.get("cache_n") or 0)

    cached_tokens = None
    ptd = u.get("prompt_tokens_details")
    if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
        cached_tokens = ptd.get("cached_tokens")
    elif t.get("cache_n") is not None:
        cached_tokens = t.get("cache_n")

    completion_tokens = u.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = t.get("predicted_n")
    if completion_tokens is None and n_deltas is not None:
        completion_tokens = n_deltas

    decode_tokens = max(int(completion_tokens) - 1, 0) if completion_tokens is not None else None

    eff_decode_ms = decode_ms
    if (eff_decode_ms is None or eff_decode_ms <= 0) and decode_tokens and wall_ms is not None and ttft_ms is not None:
        fallback = wall_ms - ttft_ms
        if fallback > 0:
            eff_decode_ms = fallback

    tg_tps = (
        round(decode_tokens / (eff_decode_ms / 1000.0), 2)
        if (decode_tokens and eff_decode_ms and eff_decode_ms > 0)
        else None
    )
    itl_ms = (
        round(eff_decode_ms / decode_tokens, 2)
        if (decode_tokens and eff_decode_ms and eff_decode_ms > 0)
        else None
    )
    pp_tps = (
        round(prompt_tokens / (ttft_ms / 1000.0), 1)
        if (prompt_tokens and ttft_ms and ttft_ms > 0)
        else None
    )
    e2e_tps = (
        round(completion_tokens / (wall_ms / 1000.0), 2)
        if (completion_tokens and wall_ms and wall_ms > 0)
        else None
    )

    return {
        "ttft_ms": None if ttft_ms is None else round(ttft_ms, 1),
        "decode_ms": None if eff_decode_ms is None else round(eff_decode_ms, 1),
        "wall_ms": None if wall_ms is None else round(wall_ms, 1),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "decode_tokens": decode_tokens,
        "n_deltas": n_deltas,
        "tg_tps": tg_tps,
        "itl_ms": itl_ms,
        "pp_tps": pp_tps,
        "e2e_tps": e2e_tps,
    }


def _synth_timings(client):
    """Synthesize a legacy `timings` dict from client metrics when an endpoint emits no `timings`."""
    return {
        "predicted_n": client.get("completion_tokens"),
        "predicted_ms": client.get("decode_ms"),
        "predicted_per_second": client.get("tg_tps"),
        "prompt_n": client.get("prompt_tokens"),
        "prompt_ms": client.get("ttft_ms"),
        "prompt_per_second": client.get("pp_tps"),
        "draft_n": None,
        "draft_n_accepted": None,
        "cache_n": client.get("cached_tokens"),
    }


def _ttft_fields(raw_timings, ttft_ms, streamed, usage=None):
    t = raw_timings or {}
    u = usage or {}
    ptd = u.get("prompt_tokens_details") if isinstance(u, dict) else None
    cache_n = t.get("cache_n")
    if cache_n is None and isinstance(ptd, dict):
        cache_n = ptd.get("cached_tokens")
    prompt_n = t.get("prompt_n")
    if prompt_n is None and isinstance(u, dict):
        prompt_n = u.get("prompt_tokens")
    return {
        "ttft_ms": None if ttft_ms is None else round(ttft_ms, 1),
        "ttft_srv_ms": None if t.get("prompt_ms") is None else round(t["prompt_ms"], 1),
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "streamed": streamed,
    }


def post_ttft(path, body, timeout=1800, url=None):
    """POST with `stream: true` for unified client-side SSE timing across any OpenAI-compatible server.

    Returns the normalized response dict with:
      - `choices[0].message` (chat) or `content` (/completion)
      - `usage` (when returned by the server)
      - `timings` (server-reported if present, else synthesized from `_client`)
      - `_client`: unified client-measured SSE timings (primary apples-to-apples source)
      - `_server`: server-reported timings/vision diagnostics (None fields when absent)
      - `_ttft`: legacy TTFT summary dict
    """
    u = _normalize_url(url or URL)
    if not STREAM or (u, path) in _NO_STREAM_TIMINGS:
        t0 = time.perf_counter()
        r = post(path, body, timeout, url=u)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        raw_t = r.get("timings")
        usage = r.get("usage")
        client = _build_client_metrics(usage, raw_t, None, None, wall_ms, None)
        r["_client"] = client
        r["_server"] = _extract_server_metrics(raw_t, usage)
        r["_ttft"] = _ttft_fields(raw_t, None, False, usage)
        if raw_t is None:
            r["timings"] = _synth_timings(client)
        return r

    sb = dict(body, stream=True)
    chat = "chat/completions" in path
    with _CAP_LOCK:
        strip = set(_STRIP_KEYS.get(u, ()))
    for k in strip:
        sb.pop(k, None)
    if chat and "stream_options" not in strip:
        sb.setdefault("stream_options", {"include_usage": True})

    req = urllib.request.Request(
        u + path, data=json.dumps(sb).encode(), headers=_headers(accept="text/event-stream")
    )
    t0 = time.perf_counter()
    first_tok = None
    last_tok = None
    n_deltas = 0
    content, reasoning, tools, final = [], [], {}, {}
    finish = raw_timings = usage = None

    try:
        resp_cm = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code in (400, 422) and chat:
            # Strict OpenAI endpoints may reject optional non-standard parameters.
            err_txt = ""
            try:
                err_txt = e.read().decode("utf-8", "replace")
            except Exception:
                pass
            optional_keys = ("cache_prompt", "chat_template_kwargs", "stream_options")
            dropped = [k for k in optional_keys if k in sb and (k in err_txt or not err_txt)]
            if not dropped:
                dropped = [k for k in optional_keys if k in sb]
            if dropped:
                with _CAP_LOCK:
                    _STRIP_KEYS.setdefault(u, set()).update(dropped)
                return post_ttft(path, body, timeout=timeout, url=u)
        raise

    with resp_cm as resp:
        if "text/event-stream" not in (resp.headers.get("Content-Type") or ""):
            r = json.load(resp)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            raw_t = r.get("timings")
            usage = r.get("usage")
            client = _build_client_metrics(usage, raw_t, None, None, wall_ms, None)
            r["_client"] = client
            r["_server"] = _extract_server_metrics(raw_t, usage)
            r["_ttft"] = _ttft_fields(raw_t, None, False, usage)
            if raw_t is None:
                r["timings"] = _synth_timings(client)
            return r

        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                ch = json.loads(data)
            except Exception:
                continue
            if ch.get("error"):
                raise RuntimeError(f"stream error: {ch['error']}")
            if ch.get("timings"):
                raw_timings = ch["timings"]
            if ch.get("usage"):
                usage = ch["usage"]
            if chat:
                for c in ch.get("choices") or []:
                    d = c.get("delta") or {}
                    t = d.get("content") or ""
                    rs = d.get("reasoning_content") or d.get("reasoning") or ""
                    tcs = d.get("tool_calls") or []
                    if t or rs or tcs:
                        now = time.perf_counter() - t0
                        if first_tok is None:
                            first_tok = now
                        last_tok = now
                        n_deltas += 1
                    content.append(t)
                    reasoning.append(rs)
                    for tc in tcs:
                        cur = tools.setdefault(
                            tc.get("index", 0),
                            {"type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            cur["id"] = tc["id"]
                        f = tc.get("function") or {}
                        cur["function"]["name"] += f.get("name") or ""
                        cur["function"]["arguments"] += f.get("arguments") or ""
                    finish = c.get("finish_reason") or finish
            else:
                t = ch.get("content") or ""
                if t:
                    now = time.perf_counter() - t0
                    if first_tok is None:
                        first_tok = now
                    last_tok = now
                    n_deltas += 1
                content.append(t)
                final = ch

    wall_ms = (time.perf_counter() - t0) * 1000.0
    ttft_ms = None if first_tok is None else first_tok * 1000.0
    decode_ms = None if (first_tok is None or last_tok is None) else (last_tok - first_tok) * 1000.0

    if raw_timings is None and usage is None and n_deltas == 0:
        _NO_STREAM_TIMINGS.add((u, path))
        return post_ttft(path, body, timeout=timeout, url=u)

    client = _build_client_metrics(usage, raw_timings, ttft_ms, decode_ms, wall_ms, n_deltas)
    server = _extract_server_metrics(raw_timings, usage)

    if chat:
        msg = {"role": "assistant", "content": "".join(content)}
        if any(reasoning):
            msg["reasoning_content"] = "".join(reasoning)
        if tools:
            msg["tool_calls"] = [tools[k] for k in sorted(tools)]
        r = {
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "timings": raw_timings if raw_timings is not None else _synth_timings(client),
        }
        if usage:
            r["usage"] = usage
    else:
        r = dict(
            final,
            content="".join(content),
            timings=raw_timings if raw_timings is not None else _synth_timings(client),
        )
        if usage:
            r["usage"] = usage

    r["_client"] = client
    r["_server"] = server
    r["_ttft"] = _ttft_fields(raw_timings, ttft_ms, True, usage)
    return r


def chat_body(messages, max_tokens, temperature=0.0, top_p=None, seed=None,
              enable_thinking=False, cache_prompt=None, url=None):
    """Build a portable OpenAI `/v1/chat/completions` request body."""
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    mid, _ = discover_model(url)
    if mid:
        body["model"] = mid
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed
    if enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if cache_prompt is not None:
        body["cache_prompt"] = bool(cache_prompt)
    return body


def chat_post_ttft(messages, max_tokens, temperature=0.0, top_p=None, seed=None,
                   enable_thinking=False, cache_prompt=None, timeout=1800, url=None):
    body = chat_body(
        messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        enable_thinking=enable_thinking,
        cache_prompt=cache_prompt,
        url=url,
    )
    return post_ttft("/v1/chat/completions", body, timeout=timeout, url=url)


def ttft_stats(v):
    """Median / p95 (nearest rank) of a list of ms values, None-safe."""
    v = sorted(x for x in v if x is not None)
    if not v:
        return None, None
    n = len(v)
    med = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    return round(med, 1), round(v[max(0, -(-95 * n // 100) - 1)], 1)


def memavail():
    try:
        ssh_host = os.environ.get("TALUS_SSH_HOST", "")
        if ssh_host:
            out = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", ssh_host,
                 "awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo"],
                capture_output=True, text=True, timeout=20,
            )
            return int(out.stdout.strip())
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1048576
        return None
    except Exception:
        return None


if __name__ == "__main__":
    LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
    DEPTHS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "2000,8000,32000").split(",")]
    text = corpus()
    toks = post("/tokenize", {"content": text})["tokens"]
    res = {"label": LABEL, "time": time.strftime("%F %T"), "via": "completion",
           "timing_mode": "client_sse", "mem_avail_gib_idle": memavail(), "runs": []}
    SUFFIX = "\n\nContinue the code above:\n"

    def sample(d, off=0):
        prompt = post("/detokenize", {"tokens": toks[off:off + d]})["content"] + SUFFIX
        r = post_ttft("/completion", {"prompt": prompt, "n_predict": NPRED, "temperature": 0,
                                      "cache_prompt": False, "ignore_eos": True})
        c = r["_client"]
        s = r["_server"]
        # /completion on Talus may answer non-streamed JSON (client ttft_ms=None); fall back to server timings if so.
        pp_tps = c["pp_tps"] if c["pp_tps"] is not None else s["pp_tps"]
        tg_tps = c["tg_tps"] if c["tg_tps"] is not None else s["tg_tps"]
        run = {
            "depth": c["prompt_tokens"] or s["prompt_n"],
            "pp_tps": pp_tps,
            "tg_tps": tg_tps,
            "tg_n": c["completion_tokens"] or s["predicted_n"],
            "decode_tokens": c["decode_tokens"],
            "decode_ms": c["decode_ms"],
            "srv_pp_tps": s["pp_tps"],
            "srv_tg_tps": s["tg_tps"],
            "draft_n": s["draft_n"],
            "draft_accepted": s["draft_accepted"],
            "mem_avail_gib": memavail(),
            "ttft_ms": c["ttft_ms"],
            "ttft_srv_ms": s["prompt_ms"],
            "cache_n": s["cache_n"],
        }
        return prompt, r, run

    for d in DEPTHS:
        prompt, r, run = sample(d)
        last = (prompt, r.get("content") or "")
        print(json.dumps(run), flush=True)
        res["runs"].append(run)
    if os.environ.get("TTFT_WARM", "1") != "0" and DEPTHS:
        try:
            new = post("/detokenize", {"tokens": toks[-(300 + 50000):-50000]})["content"]
            r = post_ttft(
                "/completion",
                {"prompt": last[0] + last[1] + "\n\n# Another file:\n" + new +
                 "\n\nIn one sentence, what does the second file do?\n",
                 "n_predict": 8, "temperature": 0},
            )
            c = r["_client"]
            res["warm"] = {
                "depth": c["prompt_tokens"],
                "new_tokens": 300,
                **{k: v for k, v in r["_ttft"].items() if k != "streamed"},
            }
            print(json.dumps({"warm": res["warm"]}), flush=True)
        except Exception as e:
            res["warm"] = {"error": str(e)[:200]}
    plan = mp_order(DEPTHS)
    if plan:
        mp = [dict(x, offset=0, depth_nominal=d) for d, x in zip(DEPTHS, res["runs"])]
        try:
            for d, o in plan:
                if o + d > len(toks):
                    print(json.dumps({"mp_skip": {"depth": d, "offset": o, "corpus_tokens": len(toks)}}), flush=True)
                    continue
                _, _, run = sample(d, o)
                run.update(offset=o, depth_nominal=d)
                print(json.dumps(run), flush=True)
                mp.append(run)
        except Exception as e:
            res["mp_error"] = str(e)[:200]
        res["mp_runs"] = mp
        res["mp"] = {
            "offsets": [0] + depth_offsets(),
            "spec": os.environ.get("DEPTH_OFFSETS", "0"),
            "offsets_by_depth": {str(d): [0] + depth_offsets(d) for d in DEPTHS},
            "agg": mp_aggregate(mp),
        }
        print(json.dumps({"mp": res["mp"]}), flush=True)
    with open(os.environ.get("TALUS_RESULTS_JSONL", "results.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
