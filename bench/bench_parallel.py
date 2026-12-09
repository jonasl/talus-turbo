#!/usr/bin/env python3
"""OpenAI-compatible parallel-load benchmark: N concurrent chat requests per round at
concurrency levels 1, 2, 4, 8 (barrier-released simultaneously).

Primary metrics are measured client-side from SSE timestamps identically across all
OpenAI-compatible chat endpoints:
  agg_tps           total completion_tokens / round wall time (earliest send -> latest finish)
  per_req_tps_med   median client per-request decode tok/s: (completion_tokens - 1) / (t_last - t_first)
  ttft_p50_ms / ttft_p95_ms   client time-to-first-token spread under load
  ttft_cold_p95_ms  round-0 cold burst TTFT p95 (for PARALLEL_MODE=repeat)

usage: bench_parallel.py LABEL [levels]        (levels default "1,2,4,8")
env PARALLEL_ROUNDS=3        rounds per level (median across rounds reported)
env PARALLEL_MAX_TOKENS=256  generated tokens per request (greedy, temperature 0)
env PARALLEL_SIZES=mixed     prompt-size mix: mixed (alternate short/long), short, long
env PARALLEL_MODE=repeat     repeat (identical prompts across rounds; exercises prefix/resend cache),
                             cold (unique per-(round,slot) nonce + cache_prompt=False),
                             shared_prefix (shared system prompt + unique user suffix per slot)
env PARALLEL_THINKING=0      0 = enable_thinking:false (default), 1 = omit/allow thinking
"""
import json, os, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import chat_post_ttft, memavail, ttft_stats

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
LEVELS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8").split(",")]
ROUNDS = int(os.environ.get("PARALLEL_ROUNDS", "3"))
MAXTOK = int(os.environ.get("PARALLEL_MAX_TOKENS", "256"))
SIZES = os.environ.get("PARALLEL_SIZES", "mixed")
MODE = os.environ.get("PARALLEL_MODE", "repeat").strip().lower()
THINKING = os.environ.get("PARALLEL_THINKING", "0") != "0"

P_SHORT = (
    "Explain what a network switch does, how it differs from a router, and how "
    "MAC learning, VLANs, and spanning tree work in modern networks."
)

P_LONG = (
    "A postmortem of a production incident usually reads the same way. At "
    "some hour, a deploy or a config change goes out. For a while nothing "
    "happens, because the new code path is rare, or the change only matters "
    "under load, or a cache masks the damage until it expires. Then the error "
    "rate climbs, alerts fire, and the on-call engineer sees a picture that "
    "looks nothing like the deploy. The first hour is spent establishing what "
    "is actually broken: which endpoints fail, whether the failures are "
    "total or partial, whether retries make things better or worse, and "
    "whether the system is degrading gracefully or collapsing. The second "
    "hour is spent deciding whether to roll forward, roll back, or shed load. "
    "Rolling back is fastest when the change is the cause and the rollback is "
    "clean; rolling forward is chosen when the change fixed something worse, "
    "or when the rollback itself is risky because of schema migrations. "
    "Shedding load means turning off the feature that broke, degrading it to "
    "a cached or simplified answer, or queueing work for later. "
    "Throughout, the team communicates: a status page for users, an incident "
    "channel for the people fighting the fire, and a written log of every "
    "hypothesis, every action taken, and every observation made, because the "
    "postmortem will be written from that log and because the next on-call "
    "engineer will thank them for it. "
    "After the fire is out, the interesting work begins. The postmortem asks "
    "not who made the change but why the system allowed that change to hurt "
    "so many people for so long. Was there a test that should have caught it? "
    "A canary that should have fired? A load test that should have exercised "
    "the path? A dashboard that should have shown the damage earlier? Each of "
    "these questions has an answer, and the answer is usually a gap, not a "
    "person. The action items that come out of a good postmortem are not "
    "reminders to be more careful; they are investments in the system's "
    "ability to notice and recover: better canaries, faster rollback, smaller "
    "batches, better dashboards, chaos testing, and the unglamorous work of "
    "keeping runtimes, dependencies, and configurations under version control "
    "with the same review discipline as code. "
    "The deepest lesson is usually about coupling. The deploy changed one "
    "component, but the failure propagated through three others because they "
    "shared a queue, a schema, a connection pool, or an assumption about "
    "timing. Decoupling is expensive and boring, and it is the only thing "
    "that works: bulkheads between features, timeouts on every remote call, "
    "backpressure instead of unbounded queues, idempotent retries, and "
    "graceful degradation paths that are tested as often as the happy path. "
    "A system that fails loudly and locally is a system that can be trusted "
    "to fail, and that is what makes it possible to keep shipping."
)

SHARED_QUESTIONS = [
    "List the top three technical causes of cascading failures mentioned above.",
    "Summarize the rollback vs roll-forward trade-off in three bullet points.",
    "Explain why postmortems focus on system gaps rather than individuals.",
    "Describe the communication workflow during an active incident.",
    "What concrete decoupling mechanisms prevent blast-radius propagation?",
    "How should teams distinguish total vs partial failure in the first hour?",
    "What role does load shedding play during incident mitigation?",
    "Draft a 4-item checklist for pre-deploy canary and rollback readiness.",
]


def messages_for(slot, rnd, conc):
    if MODE == "shared_prefix":
        q = SHARED_QUESTIONS[(rnd * conc + slot) % len(SHARED_QUESTIONS)]
        return [
            {"role": "system", "content": "You are a concise site reliability engineer.\n\nReference:\n" + P_LONG},
            {"role": "user", "content": f"[agent-{conc}-{rnd}-{slot}] {q}"},
        ]
    base = P_SHORT if SIZES == "short" else (P_LONG if SIZES == "long" else (P_SHORT if slot % 2 == 0 else P_LONG))
    prefix = f"[par-c{conc}-r{rnd}-s{slot}]\n" if MODE == "cold" else ""
    return [{
        "role": "user",
        "content": (
            prefix
            + base
            + "\n\nProvide a thorough, detailed technical explanation covering key concepts, "
              "trade-offs, and concrete practical examples."
        ),
    }]


def _worker(barrier, msgs, seed, cache_prompt, out, slot):
    barrier.wait()
    t0 = time.perf_counter()
    try:
        r = chat_post_ttft(
            msgs,
            max_tokens=MAXTOK,
            temperature=0.0,
            seed=seed,
            enable_thinking=(None if THINKING else False),
            cache_prompt=cache_prompt,
            timeout=1800,
        )
        t1 = time.perf_counter()
        c = r["_client"]
        s = r["_server"]
        msg = r["choices"][0]["message"]
        content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        out[slot] = {
            "slot": slot,
            "ok": True,
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "wall_s": round(t1 - t0, 3),
            "ttft_ms": c["ttft_ms"],
            "decode_ms": c["decode_ms"],
            "tokens": c["completion_tokens"] or 0,
            "decode_tokens": c["decode_tokens"] or 0,
            "tps": c["tg_tps"],
            "itl_ms": c["itl_ms"],
            "prompt_tokens": c["prompt_tokens"],
            "cached_tokens": c["cached_tokens"],
            "srv_tps": s["tg_tps"],
            "prompt_ms": s["prompt_ms"],
            "prompt_n": s["prompt_n"],
            "draft_n": s["draft_n"],
            "draft_accepted": s["draft_accepted"],
            "chars": len(content),
            "error": None,
        }
    except Exception as e:
        t1 = time.perf_counter()
        out[slot] = {
            "slot": slot,
            "ok": False,
            "error": str(e)[:300],
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "wall_s": round(t1 - t0, 3),
        }


def run_round(n, rnd):
    barrier = threading.Barrier(n)
    out = [None] * n
    ths = []
    cache_prompt = False if MODE == "cold" else None
    for slot in range(n):
        msgs = messages_for(slot, rnd, n)
        t = threading.Thread(
            target=_worker, args=(barrier, msgs, rnd * 1000 + slot, cache_prompt, out, slot)
        )
        ths.append(t)
        t.start()
    for t in ths:
        t.join()
    ok = [x for x in out if x and x.get("ok")]
    agg = None
    if ok:
        wall = max(x["end_s"] for x in ok) - min(x["start_s"] for x in ok)
        tokens = sum(x.get("tokens") or 0 for x in ok)
        tps_list = [x["tps"] for x in ok if x.get("tps")]
        srv_tps_list = [x["srv_tps"] for x in ok if x.get("srv_tps")]
        ttft_list = [x["ttft_ms"] for x in ok if x.get("ttft_ms") is not None]
        med, p95 = ttft_stats(ttft_list)
        agg = {
            "n_ok": len(ok),
            "n_total": n,
            "wall_s": round(wall, 3),
            "tokens": tokens,
            "agg_tps": round(tokens / wall, 2) if wall > 0 else None,
            "per_req_tps_med": round(sorted(tps_list)[len(tps_list) // 2], 2) if tps_list else None,
            "srv_per_req_tps_med": (
                round(sorted(srv_tps_list)[len(srv_tps_list) // 2], 2) if srv_tps_list else None
            ),
            "ttft_p50_ms": med,
            "ttft_p95_ms": p95,
        }
    return out, agg


if __name__ == "__main__":
    out_path = os.environ.get("TALUS_RESULTS_JSONL", "results.jsonl")
    for n in LEVELS:
        round_aggs = []
        for rnd in range(ROUNDS):
            out, agg = run_round(n, rnd)
            rec = {
                "label": LABEL,
                "test": "parallel",
                "timing_mode": "client_sse",
                "mode": MODE,
                "concurrency": n,
                "round": rnd,
                "sizes": SIZES,
                "reqs": out,
                "agg": agg,
            }
            print(json.dumps(rec), flush=True)
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if agg:
                round_aggs.append(agg)
        if round_aggs:
            steady = round_aggs[1:] if (MODE == "repeat" and len(round_aggs) >= 2) else round_aggs

            def med_of(rows, key):
                v = sorted(x[key] for x in rows if x.get(key) is not None)
                if not v:
                    return None
                k = len(v)
                m = v[k // 2] if k % 2 else (v[k // 2 - 1] + v[k // 2]) / 2
                return round(m, 2) if isinstance(v[0], float) else m

            agg_rec = {
                "label": LABEL,
                "test": "parallel_agg",
                "timing_mode": "client_sse",
                "mode": MODE,
                "concurrency": n,
                "rounds": ROUNDS,
                "sizes": SIZES,
                "agg": {
                    "agg_tps": med_of(steady, "agg_tps"),
                    "agg_cold_tps": round_aggs[0].get("agg_tps"),
                    "per_req_tps_med": med_of(steady, "per_req_tps_med"),
                    "srv_per_req_tps_med": med_of(steady, "srv_per_req_tps_med"),
                    "ttft_p50_ms": med_of(steady, "ttft_p50_ms"),
                    "ttft_p95_ms": med_of(steady, "ttft_p95_ms"),
                    "ttft_cold_p95_ms": round_aggs[0].get("ttft_p95_ms"),
                    "wall_s": med_of(steady, "wall_s"),
                },
                "mem_avail_gib": memavail(),
            }
            print(json.dumps(agg_rec), flush=True)
            with open(out_path, "a") as f:
                f.write(json.dumps(agg_rec) + "\n")
