#!/usr/bin/env python3
"""Universal OpenAI-compatible prompt/decode depth benchmark via /v1/chat/completions only.

Works against any OpenAI-compatible chat endpoint (no /tokenize, /detokenize, or /completion needed).
Uses the same deterministic Python stdlib corpus as bench.py, sized to ~N tokens via a disjoint
tail-slice calibration probe (or env CHATDEPTH_CHARS_PER_TOK for byte-identical prompts across engines).

Cold prompts prepend a short unique nonce (`[bench-cold-NNN]`) in addition to sending `cache_prompt: false`,
preventing false prefix-cache hits on servers with automatic prefix caching that ignore `cache_prompt`.
The warm follow-up (`c_warm`) reuses the exact last depth conversation + model answer + ~300 new tokens
with caching allowed.

Primary metrics (`pp_tps`, `tg_tps`, `ttft_ms`) are client-measured from SSE timestamps identically across
all engines; server-reported diagnostics (`srv_pp_tps`, `srv_tg_tps`, `ttft_srv_ms`, `cache_n`, `draft_*`)
are preserved alongside when reported.

usage: chatdepth.py LABEL 2000,32000
env DEPTH_OFFSETS: per-depth corpus offset list "LIST[;MIN:LIST ...]" (as in bench.py).
env TTFT_WARM=0: skip the warm follow-up.
env CHATDEPTH_CHARS_PER_TOK: optional float (e.g. 3.8) to bypass calibration and pin exact prompt bytes.
"""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import (
    NPRED,
    chat_post_ttft,
    corpus,
    depth_offsets,
    memavail,
    mp_aggregate,
    mp_order,
)

label = sys.argv[1] if len(sys.argv) > 1 else "run"
depths = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "2000,32000").split(",")]
text = corpus()

_cold_seq = 0
last = None


def run(nchars, ntok=NPRED, msgs=None, cold=True, start=0):
    global _cold_seq, last
    if msgs is None:
        prefix = ""
        if cold:
            _cold_seq += 1
            prefix = f"[bench-cold-{_cold_seq:03d}]\n"
        msgs = [{"role": "user", "content": prefix + text[start:start + nchars] + "\n\nContinue the code above:\n"}]
    r = chat_post_ttft(
        msgs,
        max_tokens=ntok,
        temperature=0.0,
        enable_thinking=False,
        cache_prompt=(False if cold else True),
    )
    ans = r["choices"][0]["message"].get("content") or ""
    last = (msgs, ans, r["_client"], r["_server"], r["_ttft"])
    return r


pinned_ratio = os.environ.get("CHATDEPTH_CHARS_PER_TOK", "").strip()
if pinned_ratio:
    ratio = float(pinned_ratio)
else:
    # Calibrate on a disjoint tail slice (never overlaps offset=0 or c_warm's [-50000 - n : -50000]).
    cal_chars = 20000
    cal_start = max(0, len(text) - 25000)
    cal_r = run(cal_chars, ntok=1, cold=True, start=cal_start)
    cal_pt = cal_r["_client"].get("prompt_tokens")
    # Subtract ~30 template/suffix/nonce tokens so chars/token reflects body density accurately.
    eff_pt = max(1, cal_pt - 30) if (cal_pt and cal_pt > 60) else cal_pt
    ratio = cal_chars / eff_pt if eff_pt else 4.0

res = {
    "label": label,
    "time": time.strftime("%F %T"),
    "via": "chat",
    "timing_mode": "client_sse",
    "chars_per_tok": round(ratio, 4),
    "mem_avail_gib_idle": memavail(),
    "runs": [],
}


def rec(r, nominal_depth):
    c = r["_client"]
    s = r["_server"]
    depth = c["prompt_tokens"] if c["prompt_tokens"] is not None else nominal_depth
    return {
        "depth": depth,
        "pp_tps": c["pp_tps"],
        "tg_tps": c["tg_tps"],
        "tg_n": c["completion_tokens"],
        "decode_tokens": c["decode_tokens"],
        "decode_ms": c["decode_ms"],
        "itl_ms": c["itl_ms"],
        "ttft_ms": c["ttft_ms"],
        "wall_ms": c["wall_ms"],
        "cached_tokens": c["cached_tokens"],
        "srv_pp_tps": s["pp_tps"],
        "srv_tg_tps": s["tg_tps"],
        "ttft_srv_ms": s["prompt_ms"],
        "cache_n": s["cache_n"],
        "draft_n": s["draft_n"],
        "draft_accepted": s["draft_accepted"],
        "mem_avail_gib": memavail(),
    }


for d in depths:
    r_obj = run(int(d * ratio), ntok=NPRED, cold=True, start=0)
    entry = rec(r_obj, d)
    print(json.dumps(entry), flush=True)
    res["runs"].append(entry)

if os.environ.get("TTFT_WARM", "1") != "0" and depths and last is not None:
    try:
        msgs, ans, _, _, _ = last
        new_chars = int(300 * ratio)
        new_slice = text[max(0, len(text) - new_chars - 50000):max(0, len(text) - 50000)]
        warm_r = run(
            0,
            ntok=8,
            msgs=msgs + [
                {"role": "assistant", "content": ans},
                {"role": "user", "content": f"Another file:\n{new_slice}\n\nIn one sentence, what does it do?"},
            ],
            cold=False,
        )
        wc = warm_r["_client"]
        ws = warm_r["_server"]
        res["warm"] = {
            "depth": wc["prompt_tokens"],
            "new_tokens": 300,
            "ttft_ms": wc["ttft_ms"],
            "ttft_srv_ms": ws["prompt_ms"],
            "prompt_n": ws["prompt_n"],
            "cache_n": ws["cache_n"],
            "cached_tokens": wc["cached_tokens"],
        }
        print(json.dumps({"warm": res["warm"]}), flush=True)
    except Exception as e:
        res["warm"] = {"error": str(e)[:200]}

plan = mp_order(depths)
if plan:
    mp = [dict(x, offset=0, depth_nominal=d) for d, x in zip(depths, res["runs"])]
    try:
        for d, o in plan:
            st = int(o * ratio)
            nch = int(d * ratio)
            if st + nch > len(text):
                print(json.dumps({"mp_skip": {"depth": d, "offset": o, "corpus_chars": len(text)}}), flush=True)
                continue
            r_obj = run(nch, ntok=NPRED, cold=True, start=st)
            entry = dict(rec(r_obj, d), offset=o, depth_nominal=d)
            print(json.dumps(entry), flush=True)
            mp.append(entry)
    except Exception as e:
        res["mp_error"] = str(e)[:200]
    res["mp_runs"] = mp
    res["mp"] = {
        "offsets": [0] + depth_offsets(),
        "spec": os.environ.get("DEPTH_OFFSETS", "0"),
        "offsets_by_depth": {str(d): [0] + depth_offsets(d) for d in depths},
        "agg": mp_aggregate(mp),
    }
    print(json.dumps({"mp": res["mp"]}), flush=True)

with open(os.environ.get("TALUS_RESULTS_JSONL", "results.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
