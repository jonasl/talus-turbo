#!/usr/bin/env python3
"""OpenAI-compatible multimodal vision benchmark: image requests, solo and batched.

Primary metrics are measured client-side from SSE timestamps identically across all
OpenAI-compatible endpoints (`per_req_tps_med`, `agg_tps`, `ttft_p50_ms`, `ttft_p95_ms`,
cold vs warm TTFT). Server-reported `vision_ms` / `vision_prep_ms` are recorded when available.

usage: bench_vision.py LABEL [solo,batch]

env VISION_IMAGE=<png path>     base image (default /home/jlo/src/elephant_sunset_qwen21.png
                                if present, else a deterministic 1024x1024 gradient PNG)
env VISION_CACHE_DIR=<dir>      cache directory for generated PNGs (default bench/.cache)
env VISION_SOLO_ROUNDS=4        sequential single image+text requests
env VISION_BATCH_ROUNDS=3       rounds of concurrent image requests
env VISION_BATCH_CONCURRENCY=4  concurrent requests per batch round
env VISION_MAX_TOKENS=128       generated tokens per request (greedy)
env VISION_VARY=1               1 = distinct synthetic images per slot (each pays tower encode);
                                0 = same image for every slot (exercises vision row cache)
env VISION_THINKING=0           0 = enable_thinking:false (default), 1 = omit/allow thinking
"""
import base64, json, os, struct, sys, threading, time, zlib

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH_DIR)
from bench import chat_post_ttft, memavail, ttft_stats

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
BENCHES = (sys.argv[2] if len(sys.argv) > 2 else "solo,batch").split(",")
SOLO_ROUNDS = int(os.environ.get("VISION_SOLO_ROUNDS", "4"))
BATCH_ROUNDS = int(os.environ.get("VISION_BATCH_ROUNDS", "3"))
BATCH_CONC = int(os.environ.get("VISION_BATCH_CONCURRENCY", "4"))
MAXTOK = int(os.environ.get("VISION_MAX_TOKENS", "128"))
VARY = os.environ.get("VISION_VARY", "1") != "0"
THINKING = os.environ.get("VISION_THINKING", "0") != "0"

BASE_IMAGE = os.environ.get("VISION_IMAGE", "").strip()
RUN_SALT = int(os.environ.get("VISION_SEED", str(int(time.time() * 1000) & 0xFFFF)))

QUESTIONS = [
    "Describe what this image shows in detail.",
    "What is the dominant color palette of this image?",
    "Describe the composition and lighting of this image.",
    "What objects, textures or patterns can you identify in this image?",
]


def synth_png_bytes(w=1024, h=1024, seed=0):
    """Fast deterministic RGB gradient PNG in memory, pure stdlib (no PIL)."""
    # Build one 1024-pixel base row pattern and shift per scanline for rich non-trivial content.
    row_base = bytearray(3 * (w + 256))
    s1 = (seed * 29) & 255
    s2 = (seed * 11) & 255
    s3 = (seed * 3) & 255
    for x in range(w + 256):
        o = 3 * x
        row_base[o] = (x * 7 + s1) & 255
        row_base[o + 1] = (x * 3 + s2) & 255
        row_base[o + 2] = (x * 11 + s3) & 255
    mv = memoryview(row_base)
    raw = bytearray()
    for y in range(h):
        shift = ((y * 13 + seed * 5) & 255) * 3
        raw.append(0)
        raw.extend(mv[shift:shift + 3 * w])
    # Stamp seed into pixel (0,0) so every unique seed has unique decoded RGB pixels.
    raw[1] = seed & 255
    raw[2] = (seed >> 8) & 255
    raw[3] = ((seed >> 16) ^ 0xA5) & 255

    def chunk(t, d):
        c = t + d
        return struct.pack(">I", len(d)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 1))
        + chunk(b"IEND", b"")
    )


def bytes_to_data_url(b):
    return "data:image/png;base64," + base64.b64encode(b).decode()


def base_image_url():
    if BASE_IMAGE and os.path.exists(BASE_IMAGE):
        with open(BASE_IMAGE, "rb") as f:
            return bytes_to_data_url(f.read())
    # Default: fresh 1024x1024 synthetic image per run so solo round 0 is genuinely cold
    # even against a long-lived server, while solo rounds 1..N-1 reuse the exact same pixels.
    return bytes_to_data_url(synth_png_bytes(1024, 1024, seed=RUN_SALT * 1009 + 7))


def messages_for(image_url, qi):
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": QUESTIONS[qi % len(QUESTIONS)]},
            {"type": "image_url", "image_url": {"url": image_url}},
        ],
    }]


def do_request(image_url, qi, seed):
    t0 = time.perf_counter()
    try:
        r = chat_post_ttft(
            messages_for(image_url, qi),
            max_tokens=MAXTOK,
            temperature=0.0,
            seed=seed,
            enable_thinking=(None if THINKING else False),
            timeout=1800,
        )
        t1 = time.perf_counter()
        c = r["_client"]
        s = r["_server"]
        msg = r["choices"][0]["message"]
        content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        return {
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
            "srv_tps": s["tg_tps"],
            "vision_ms": s["vision_ms"],
            "vision_prep_ms": s["vision_prep_ms"],
            "prompt_ms": s["prompt_ms"],
            "prompt_n": s["prompt_n"],
            "chars": len(content),
            "error": None,
        }
    except Exception as e:
        t1 = time.perf_counter()
        return {
            "ok": False,
            "error": str(e)[:300],
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "wall_s": round(t1 - t0, 3),
        }


def _worker(barrier, image_url, qi, seed, out, slot):
    barrier.wait()
    out[slot] = do_request(image_url, qi, seed)


def agg_of(reqs):
    ok = [x for x in reqs if x and x.get("ok")]
    if not ok:
        return None
    wall = max(x["end_s"] for x in ok) - min(x["start_s"] for x in ok)
    tokens = sum(x.get("tokens") or 0 for x in ok)
    tps = [x["tps"] for x in ok if x.get("tps")]
    srv_tps = [x["srv_tps"] for x in ok if x.get("srv_tps")]
    vis = [x["vision_ms"] for x in ok if x.get("vision_ms") is not None]
    ttfts = [x["ttft_ms"] for x in ok if x.get("ttft_ms") is not None]
    med, p95 = ttft_stats(ttfts)
    return {
        "n_ok": len(ok),
        "n_total": len(reqs),
        "wall_s": round(wall, 3),
        "tokens": tokens,
        "agg_tps": round(tokens / wall, 2) if wall > 0 else None,
        "per_req_tps_med": round(sorted(tps)[len(tps) // 2], 2) if tps else None,
        "srv_per_req_tps_med": round(sorted(srv_tps)[len(srv_tps) // 2], 2) if srv_tps else None,
        "ttft_p50_ms": med,
        "ttft_p95_ms": p95,
        "vision_ms_med": round(sorted(vis)[len(vis) // 2], 1) if vis else None,
        "vision_ms_max": round(max(vis), 1) if vis else None,
    }


def _med_agg(aggs):
    """Compute true per-field median across a list of single-round agg dicts."""
    good = [a for a in aggs if a]
    if not good:
        return None

    def med_of(key):
        v = sorted(x[key] for x in good if x.get(key) is not None)
        if not v:
            return None
        n = len(v)
        m = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
        return round(m, 2) if isinstance(v[0], float) else m

    return {
        "n_ok": sum(x.get("n_ok", 0) for x in good),
        "n_total": sum(x.get("n_total", 0) for x in good),
        "wall_s": med_of("wall_s"),
        "tokens": med_of("tokens"),
        "agg_tps": med_of("agg_tps"),
        "per_req_tps_med": med_of("per_req_tps_med"),
        "srv_per_req_tps_med": med_of("srv_per_req_tps_med"),
        "ttft_p50_ms": med_of("ttft_p50_ms"),
        "ttft_p95_ms": med_of("ttft_p95_ms"),
        "vision_ms_med": med_of("vision_ms_med"),
        "vision_ms_max": med_of("vision_ms_max"),
    }


def run_solo(img, out_path):
    reqs = []
    for rnd in range(SOLO_ROUNDS):
        r = do_request(img, rnd, 1000 + rnd)
        reqs.append(r)
    warm_aggs = [agg_of([x]) for x in reqs[1:] if x.get("ok")]
    rec = {
        "label": LABEL,
        "test": "vision_solo",
        "timing_mode": "client_sse",
        "rounds": SOLO_ROUNDS,
        "reqs": reqs,
        "agg": agg_of(reqs),
        "agg_cold_first": agg_of(reqs[:1]),
        "agg_warm_med": _med_agg(warm_aggs),
        "mem_avail_gib": memavail(),
    }
    print(json.dumps(rec), flush=True)
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def run_batch(img, vary, out_path):
    rounds = []
    for rnd in range(BATCH_ROUNDS):
        barrier = threading.Barrier(BATCH_CONC)
        out = [None] * BATCH_CONC
        ths = []
        for slot in range(BATCH_CONC):
            if vary:
                iu = bytes_to_data_url(
                    synth_png_bytes(1024, 1024, seed=RUN_SALT * 10000 + rnd * 100 + slot + 1)
                )
            else:
                iu = img
            t = threading.Thread(
                target=_worker, args=(barrier, iu, slot, rnd * 100 + slot, out, slot)
            )
            ths.append(t)
            t.start()
        for t in ths:
            t.join()
        a = agg_of(out)
        rounds.append(a)
        round_rec = {
            "label": LABEL,
            "test": "vision_batch_round",
            "timing_mode": "client_sse",
            "concurrency": BATCH_CONC,
            "round": rnd,
            "vary": vary,
            "agg": a,
            "reqs": out,
        }
        print(json.dumps({k: v for k, v in round_rec.items() if k != "reqs"}), flush=True)
        with open(out_path, "a") as f:
            f.write(json.dumps(round_rec) + "\n")

    good = [x for x in rounds if x and x.get("agg_tps") is not None]

    def med_of(key):
        v = sorted(x[key] for x in good if x.get(key) is not None)
        return v[len(v) // 2] if v else None

    rec = {
        "label": LABEL,
        "test": "vision_batch",
        "timing_mode": "client_sse",
        "concurrency": BATCH_CONC,
        "rounds": BATCH_ROUNDS,
        "vary": vary,
        "agg": {
            "agg_tps": med_of("agg_tps"),
            "per_req_tps_med": med_of("per_req_tps_med"),
            "srv_per_req_tps_med": med_of("srv_per_req_tps_med"),
            "ttft_p50_ms": med_of("ttft_p50_ms"),
            "ttft_p95_ms": med_of("ttft_p95_ms"),
            "vision_ms_med": med_of("vision_ms_med"),
            "wall_s": med_of("wall_s"),
        },
        "mem_avail_gib": memavail(),
    }
    print(json.dumps(rec), flush=True)
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    out_path = os.environ.get("TALUS_RESULTS_JSONL", "results.jsonl")
    img = base_image_url()
    for b in BENCHES:
        if b == "solo":
            run_solo(img, out_path)
        elif b == "batch":
            run_batch(img, VARY, out_path)
