#!/usr/bin/env python3
"""vision_sweep - per-size vision encode time and TTFT against a live talus-server.

The table the engine's own numbers tell: since the `vision_ms` plumbing landed (the engine
speaks a `VMS` protocol line per request and the server surfaces `timings.vision_ms` - plus
its decode+resize share as `timings.vision_prep_ms` where the tower split it - on the
response), the encode column is a hard per-request measurement, not a TTFT delta. TTFT stays
as the latency view; `vision_bench.py` next door covers the interference suite.

Phase protocol (what the table columns mean, same definitions since 2026-11-28):
  cold     one image request, cache-busted, after a 35 s idle gap (GPU idle clocks - the
           genuine cold case; the engine was found to recover them in < 0.2 s)
  warm     cache-busted image requests back to back (encoder hot)
  cached   the cold request resent VERBATIM - a full conversation-cache prefix hit
  baseline text-only floor at every size; the `text-*` control phase pair isolates what
           cached TEXT costs (the matched-token control behind finding 2: cached text is
           free, and was not yet cached images)

Cache busting is a fresh random `[case sNNNNN]` tag in the prompt - no server knobs needed.
Images are deterministic synthetic photos (seeded from width and height): same size means
identical bytes across runs and machines, so rows compare across builds.  Pillow is the one
non-stdlib dependency.

One caveat on a freshly-booted engine: the tower loads lazily, so the first cold request
carries its ~5 s bring-up inside TTFT (the `vision_ms` encode column is unaffected - it
measures the encode only).  A throwaway image request before the sweep removes the skew if
TTFT comparability to mid-session runs matters.

  python3 tools/vision_sweep.py --out vsweep-20261129.jsonl run
  python3 tools/vision_sweep.py --out vsweep-20261129.jsonl control
  python3 tools/vision_sweep.py --out vsweep-20261129.jsonl batch
  python3 tools/vision_sweep.py --out vsweep-20261129.jsonl report --in vsweep-20261129.jsonl
"""

import argparse
import base64
import glob
import hashlib
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8081"
TEXT = "Describe this image in one short paragraph."
REPS_BASE, REPS_WARM, REPS_CACHED = 3, 3, 2
IDLE_S = 35
MAX_TOKENS = 256  # reasoning model: less is swallowed by reasoning deltas before content starts

# vision_bench-style ~78-word paragraph x 41 ~= 4080 tokens, for the matched-token control
PARA = (
    "The harbour light came up green and the ferries resumed their patient crossing, "
    "while on the seawall a row of gulls renegotiated a bag of chips with the same "
    "seriousness the engineers once brought to the bridge. Wind off the channel carried "
    "diesel and cold salt, and the town pulled its collars up around itself, grateful "
    "for the grey. Somewhere behind the fishmongers a radio played a tune from a decade "
    "nobody remembers fondly, and the market stalls folded their awnings one by one, "
    "each click of the mechanism a small period at the end of a wet, ordinary afternoon."
)

SIZES = [
    (448, 448),      # ViT patch-grid reference
    (512, 512),      # nsbradley88/talus-public#3 matched row
    (768, 768),      # nsbradley88/talus-public#3 matched row
    (1024, 512),     # nsbradley88/talus-public#3 matched row (non-square)
    (1024, 1024),
    (1280, 720),
    (1920, 1080),    # common desktop/video
    (2560, 1440),
    (3840, 2160),    # 4K
    (4096, 4096),
    (6000, 4000),    # above smart_resize bound -> expect saturation
]


def make_photo(w, h, seed, path, palette_offset=0):
    """Deterministic photo-like image: smooth multiband gradient + luminance noise.
    Dense enough that PNG does not compress it to nothing; any photo encodes at the
    same cost (the tower is dense compute), this is purely about transfer honesty.
    Pillow is imported lazily: only the measuring modes need it, not `report`."""
    from PIL import Image, ImageDraw
    rnd = random.Random(seed)
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    bands = 6
    for i in range(bands):
        c0 = tuple(((i + palette_offset) * 37 + k * 91) % 256 for k in range(3))
        c1 = tuple(((i + palette_offset) * 91 + k * 47 + 140) % 256 for k in range(3))
        x0, y0 = 0, h * i // bands
        x1, y1 = w, h * (i + 1) // bands
        d.rectangle([x0, y0, x1, y1], fill=c0)
        d.ellipse([x0 - w // 3, y0 - h // 6, x1 + w // 3, y1 + h // 6], fill=c1)
    px = img.load()
    step = max(1, int((w * h / 400_000) ** 0.5))  # keep the noise cost at O(400k) pixels
    for yy in range(0, h, step):
        for xx in range(0, w, step):
            n = rnd.randint(-18, 18)
            r, g, b = px[xx, yy]
            px[xx, yy] = (max(0, min(255, r + n)), max(0, min(255, g + n)), max(0, min(255, b + n)))
    img.save(path, "PNG")
    return path


def tag():
    return "s%05d" % random.randint(0, 99999)


def msg_img(text, image_b64, case):
    return [
        {"role": "user", "content": [
            {"type": "text", "text": f"[case {case}] {text}"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64}},
        ]}
    ]


def msg_txt(text, case):
    return [{"role": "user", "content": f"[case {case}] {text}"}]


def post_stream(base, body, timeout=900):
    """One streaming chat request -> dict with ttft_s/total_s/usage/timings/text/err.

    SSE with stream_options.include_usage: the closing chunks carry usage and the
    server-measured `timings` (including vision_ms on engines that speak VMS). The model
    is a reasoning variant, so TTFT is the first non-empty content or reasoning_content
    delta."""
    body = dict(body)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.monotonic()
    out = {
        "ttft_s": None,
        "total_s": None,
        "usage": None,
        "timings": None,
        "text": "",
        "content": "",
        "reply_sha256": None,
        "err": None,
    }
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, r as f:
            buf = b""
            text = []
            content = []
            reasoning = []
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n\n" in buf:
                    ev, buf = buf.split(b"\n\n", 1)
                    for line in ev.decode(errors="replace").split("\n"):
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            continue
                        j = json.loads(data)
                        for ch in j.get("choices", []):
                            d = ch.get("delta", {})
                            c_piece = d.get("content") or ""
                            r_piece = d.get("reasoning_content") or ""
                            piece = c_piece or r_piece
                            if piece and out["ttft_s"] is None:
                                out["ttft_s"] = time.monotonic() - t0
                            if c_piece:
                                content.append(c_piece)
                            if r_piece:
                                reasoning.append(r_piece)
                            text.append(piece)
                        if j.get("usage"):
                            out["usage"] = j["usage"]
                        if j.get("timings"):
                            out["timings"] = j["timings"]
            out["total_s"] = time.monotonic() - t0
            out["text"] = "".join(text)[:120]
            out["content"] = "".join(content)
            h = hashlib.sha256()
            h.update("".join(reasoning).encode())
            h.update(b"\x00")
            h.update(out["content"].encode())
            out["reply_sha256"] = h.hexdigest()[:16]
    except Exception as e:  # noqa: BLE001 - the sweep reports, it does not crash
        out["err"] = f"{type(e).__name__}: {e}"
        out["total_s"] = time.monotonic() - t0
    return out


class Log:
    def __init__(self, path, base):
        self.path, self.base = path, base
        self._mu = threading.Lock()

    def phase(self, w, h, phase, body, extra=None):
        r = post_stream(self.base, body)
        row = {"w": w, "h": h, "phase": phase, "ts": time.strftime("%H:%M:%S")}
        if extra:
            row.update(extra)
        # Keep `content` in memory for multi-turn continuation; omit verbose full content from jsonl.
        logged = {k: v for k, v in r.items() if k != "content"}
        row.update(logged)
        with self._mu:
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")
            ttft = r["ttft_s"]
            vis = (r.get("timings") or {}).get("vision_ms")
            vprep = (r.get("timings") or {}).get("vision_prep_ms")
            # `px=` is what a tower fed already-resized pixels would have paid: the total
            # without the decode+resize share.  It exists only where the engine split them.
            px_seg = "" if vis is None or vprep is None else \
                f" prep={format(vprep, '.1f')} px={format(vis - vprep, '.1f')}"
            cached = ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            cached_s = "" if cached is None else f" cached={cached}"
            print(f"{w}x{h} {phase:14s} ttft={'' if ttft is None else format(ttft * 1000, '.0f') + ' ms':>9s} "
                  f"vision_ms={'' if vis is None else format(vis, '.1f'):>8s}{px_seg} "
                  f"prompt_n={'' if not r['usage'] else r['usage'].get('prompt_tokens')}{cached_s} err={r['err']}",
                  flush=True)
        return r

    def row(self, **kw):
        with self._mu:
            with open(self.path, "a") as f:
                f.write(json.dumps(kw) + "\n")


def photo_b64(img_dir, w, h, seed=None, tag_name=None, palette_offset=0):
    sd = (w * 7919 + h) % 99991 if seed is None else seed
    name = f"vsweep-{w}x{h}.png" if not tag_name else f"vsweep-{w}x{h}-{tag_name}.png"
    path = make_photo(w, h, sd, os.path.join(img_dir, name), palette_offset=palette_offset)
    return base64.b64encode(open(path, "rb").read()).decode()


def parse_wh(spec):
    parts = spec.lower().strip().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected WxH, got {spec!r}")
    return int(parts[0]), int(parts[1])


def parse_sizes(spec):
    """--only '1024x1024,3840x2160' -> those SIZES entries; empty -> all."""
    if not spec:
        return list(SIZES)
    want = {tuple(int(v) for v in x.lower().replace("x", " ").split()) for x in spec.split(",")}
    out = [s for s in SIZES if tuple(s) in want]
    missing = want - {tuple(s) for s in out}
    if missing:
        sys.exit(f"vision_sweep: sizes outside the reference set: {sorted(missing)} "
                 f"(known: {', '.join(f'{w}x{h}' for w, h in SIZES)})")
    return out


def cmd_run(args):
    log = Log(args.out, args.base)
    img_dir = args.img_dir or (os.path.dirname(os.path.abspath(args.out)) or ".")
    os.makedirs(img_dir, exist_ok=True)
    for w, h in parse_sizes(args.only):
        b64 = photo_b64(img_dir, w, h)
        print(f"== {w}x{h} png={len(b64) * 3 // 4 // 1024} KiB", flush=True)
        for _ in range(REPS_BASE):  # text-only floor at this size
            log.phase(w, h, "baseline", {"messages": msg_txt(TEXT, tag()),
                                         "max_tokens": MAX_TOKENS, "temperature": 0})
        time.sleep(IDLE_S)
        cold_body = {"messages": msg_img(TEXT, b64, tag()),
                     "max_tokens": MAX_TOKENS, "temperature": 0}
        cold = log.phase(w, h, "cold", cold_body)
        warms = [log.phase(w, h, "warm", {"messages": msg_img(TEXT, b64, tag()),
                                          "max_tokens": MAX_TOKENS, "temperature": 0})
                 for _ in range(REPS_WARM)]
        cached = [log.phase(w, h, "cached", cold_body) for _ in range(REPS_CACHED)]

        def med(rows, key="ttft_s"):
            vals = [r[key] * 1000 for r in rows if r.get(key)]
            return round(statistics.median(vals), 1) if vals else None

        def med_v(rows, key="vision_ms"):
            vals = [(r.get("timings") or {}).get(key) for r in rows]
            vals = [v for v in vals if v]
            return round(statistics.median(vals), 1) if vals else None

        def sub(a, b):
            return None if not a or not b else round(a - b, 1)

        cold_v, cold_p = med_v([cold]), med_v([cold], "vision_prep_ms")
        log.row(w=w, h=h, kind="summary",
                cold_ms=med([cold]), warm_ms=med(warms), cached_ms=med(cached),
                cold_vision_ms=cold_v, warm_vision_ms=med_v(warms), cached_vision_ms=med_v(cached),
                cold_vision_prep_ms=cold_p, cold_from_px_ms=sub(cold_v, cold_p),
                cold_usage=cold.get("usage"), content_sample=cold.get("text"))
    print("SWEEP DONE", flush=True)


def cmd_control(args):
    """Matched-token text control: what cached TEXT costs next to what cached IMAGES cost."""
    log = Log(args.out, args.base)
    img_dir = args.img_dir or (os.path.dirname(os.path.abspath(args.out)) or ".")
    big_text = ("\n\n".join([PARA] * args.paras)) + \
        "\n\nAnswer in one short sentence: how many paragraphs were above?"
    for _ in range(3):  # busted back to back, for the fresh-prefill floor
        log.phase(0, 0, "text-busted", {"messages": msg_txt(big_text, tag()),
                                        "max_tokens": MAX_TOKENS, "temperature": 0})
    cached_body = {"messages": msg_txt(big_text, "txt4kfixed"),
                   "max_tokens": MAX_TOKENS, "temperature": 0}
    log.phase(0, 0, "text-cold", cached_body)     # first touch of this tag
    log.phase(0, 0, "text-cached", cached_body)   # verbatim resend = full prefix hit
    for w, h in parse_sizes(args.replay):
        b64 = photo_b64(img_dir, w, h)
        time.sleep(IDLE_S)
        log.phase(w, h, "cold2", {"messages": msg_img(TEXT, b64, tag()),
                                  "max_tokens": MAX_TOKENS, "temperature": 0})
        for _ in range(2):
            log.phase(w, h, "warm2", {"messages": msg_img(TEXT, b64, tag()),
                                      "max_tokens": MAX_TOKENS, "temperature": 0})
    print("CONTROL DONE", flush=True)


def cmd_batch(args):
    """Interleaved multi-turn slot-reuse + concurrent 4-slot BPREFILL parity & latency."""
    log = Log(args.out, args.base)
    img_dir = args.img_dir or (os.path.dirname(os.path.abspath(args.out)) or ".")
    os.makedirs(img_dir, exist_ok=True)

    mt_w, mt_h = parse_wh(args.mt_size)
    c1_w, c1_h = parse_wh(args.conc_img1)
    c2_w, c2_h = parse_wh(args.conc_img2)
    b64_a = photo_b64(img_dir, mt_w, mt_h, seed=(mt_w * 7919 + mt_h) % 99991, tag_name="mtA", palette_offset=0)
    b64_b = photo_b64(img_dir, mt_w, mt_h, seed=(mt_w * 6997 + mt_h + 17) % 99991, tag_name="mtB", palette_offset=3)
    b64_c1 = photo_b64(img_dir, c1_w, c1_h, seed=(c1_w * 7919 + c1_h) % 99991, tag_name="c1", palette_offset=1)
    b64_c2 = photo_b64(img_dir, c2_w, c2_h, seed=(c2_w * 7919 + c2_h + 31) % 99991, tag_name="c2", palette_offset=4)

    extra_kwargs = {} if args.thinking else {"chat_template_kwargs": {"enable_thinking": False}}

    print(f"== 1) Interleaved multi-turn slot reuse ({mt_w}x{mt_h} imgA -> text -> Turn 2 imgA / imgA+imgB, collision) ==", flush=True)
    mt_case = tag()
    msgs_t1 = msg_img("State the primary visual pattern and colors in one short sentence.", b64_a, mt_case)
    t1 = log.phase(mt_w, mt_h, "mt-turn1", {
        "messages": msgs_t1, "max_tokens": 64, "temperature": 0, **extra_kwargs,
    })

    # Interleaved text request forces another slot to run between Turn 1 and Turn 2.
    inter_text = "\n\n".join([PARA] * args.interleave_paras) + "\n\nSummarize the harbour scene in one sentence."
    log.phase(0, 0, "mt-interleave", {
        "messages": msg_txt(inter_text, tag()), "max_tokens": 32, "temperature": 0, **extra_kwargs,
    })

    asst_t1 = t1.get("content") or t1.get("text") or "A striped gradient."
    msgs_t2_text = msgs_t1 + [
        {"role": "assistant", "content": asst_t1},
        {"role": "user", "content": "Repeat that answer in uppercase."},
    ]
    t2_txt = log.phase(mt_w, mt_h, "mt-turn2-text", {
        "messages": msgs_t2_text, "max_tokens": 64, "temperature": 0, **extra_kwargs,
    })

    # Interleave a second text request before Turn 2 with a new second image (imgA cached, only imgB encoded/uploaded).
    log.phase(0, 0, "mt-interleave2", {
        "messages": msg_txt(inter_text, tag()), "max_tokens": 32, "temperature": 0, **extra_kwargs,
    })
    msgs_t2_img2 = msgs_t1 + [
        {"role": "assistant", "content": asst_t1},
        {"role": "user", "content": [
            {"type": "text", "text": "Compare this second image to the first in one short sentence."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64_b}},
        ]},
    ]
    t2_img2 = log.phase(mt_w, mt_h, "mt-turn2-img2", {
        "messages": msgs_t2_img2, "max_tokens": 64, "temperature": 0, **extra_kwargs,
    })

    # Collision check: imgB with Turn 1's identical text, tag, and dimensions must miss KV cache (0 cached tokens).
    coll = log.phase(mt_w, mt_h, "mt-collision", {
        "messages": msg_img("State the primary visual pattern and colors in one short sentence.", b64_b, mt_case),
        "max_tokens": 64, "temperature": 0, **extra_kwargs,
    })

    print(f"== 2) Concurrent 4-slot BPREFILL ({c1_w}x{c1_h}, {c2_w}x{c2_h}, 2 long texts; cache_prompt=false) ==", flush=True)
    c1_case, c2_case = tag(), tag()
    c1_body = {"messages": msg_img(TEXT, b64_c1, c1_case), "max_tokens": args.conc_max_tokens,
               "temperature": 0, "cache_prompt": False}
    c2_body = {"messages": msg_img(TEXT, b64_c2, c2_case), "max_tokens": args.conc_max_tokens,
               "temperature": 0, "cache_prompt": False}
    solo1 = log.phase(c1_w, c1_h, "conc-solo-img1", c1_body)
    solo2 = log.phase(c2_w, c2_h, "conc-solo-img2", c2_body)

    txt1_body = {
        "messages": msg_txt("\n\n".join([PARA] * args.conc_paras1) + "\n\nCount to 40 in words.", tag()),
        "max_tokens": args.conc_max_tokens, "temperature": 0, "cache_prompt": False,
    }
    txt2_body = {
        "messages": msg_txt("\n\n".join([PARA] * args.conc_paras2) + "\n\nCount to 40 in words.", tag()),
        "max_tokens": max(64, args.conc_max_tokens - 40), "temperature": 0, "cache_prompt": False,
    }

    conc_out = {}
    def run_conc(key, w, h, phase, body, delay_s):
        if delay_s:
            time.sleep(delay_s)
        conc_out[key] = log.phase(w, h, phase, body)

    t_wall0 = time.monotonic()
    threads = [
        threading.Thread(target=run_conc, args=("txt1", 0, 0, "conc-txt1", txt1_body, 0.0)),
        threading.Thread(target=run_conc, args=("img1", c1_w, c1_h, "conc-img1", c1_body, 0.05)),
        threading.Thread(target=run_conc, args=("txt2", 0, 0, "conc-txt2", txt2_body, 0.10)),
        threading.Thread(target=run_conc, args=("img2", c2_w, c2_h, "conc-img2", c2_body, 0.15)),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    conc_wall_s = round(time.monotonic() - t_wall0, 3)

    p1 = (solo1.get("reply_sha256") is not None
          and conc_out["img1"].get("reply_sha256") == solo1.get("reply_sha256")
          and not conc_out["img1"].get("err"))
    p2 = (solo2.get("reply_sha256") is not None
          and conc_out["img2"].get("reply_sha256") == solo2.get("reply_sha256")
          and not conc_out["img2"].get("err"))

    def cached_of(r):
        return ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")

    def vis_of(r):
        return (r.get("timings") or {}).get("vision_ms")

    def vprep_of(r):
        return (r.get("timings") or {}).get("vision_prep_ms")

    log.row(kind="batch_summary",
            mt_size=f"{mt_w}x{mt_h}",
            mt_turn1_prompt_n=(t1.get("usage") or {}).get("prompt_tokens"),
            mt_turn2_text_cached=cached_of(t2_txt),
            mt_turn2_text_vision_ms=vis_of(t2_txt),
            mt_turn2_img2_cached=cached_of(t2_img2),
            mt_turn2_img2_vision_ms=vis_of(t2_img2),
            mt_turn2_img2_vision_prep_ms=vprep_of(t2_img2),
            mt_collision_cached=cached_of(coll),
            conc_wall_s=conc_wall_s,
            conc_img1_parity=p1,
            conc_img2_parity=p2)
    print(f"BATCH DONE wall={conc_wall_s:.2f}s parity_img1={p1} parity_img2={p2} "
          f"mt_t2_text_cached={cached_of(t2_txt)} mt_t2_img2_cached={cached_of(t2_img2)} "
          f"collision_cached={cached_of(coll)}", flush=True)


# report accepts the phase names of the current tool and the historical files alike
ALIAS = {"busted": "cold", "cold2": "cold", "warm2": "warm",
         "text4k-warm": "text-busted", "text4k-cold": "text-cold", "text4k-cached": "text-cached"}


def cmd_report(args):
    all_objs = []
    for line in open(args.in_):
        if line.strip().startswith("{"):
            all_objs.append(json.loads(line))
    rows = []
    for r in all_objs:
        if r.get("phase"):
            r = dict(r)
            r["phase"] = ALIAS.get(r["phase"], r["phase"])
            rows.append(r)
    rows = [r for r in rows if not r.get("err")]
    batch_summaries = [r for r in all_objs if r.get("kind") == "batch_summary"]
    sweep_phases = {"baseline", "cold", "warm", "cached"}
    sizes, seen = [], set()
    for r in rows:
        k = (r["w"], r["h"])
        if k not in seen and r["w"] and r["phase"] in sweep_phases:
            seen.add(k)
            sizes.append(k)

    def sel(w, h, ph):
        return [r for r in rows if r.get("w") == w and r.get("h") == h and r["phase"] == ph]

    def ttft(ph_rows):
        vals = [r["ttft_s"] for r in ph_rows if r.get("ttft_s")]
        return round(statistics.median(vals), 2) if vals else None

    def enc(ph_rows, key="vision_ms"):
        vals = [(r.get("timings") or {}).get(key) for r in ph_rows]
        vals = [v for v in vals if v is not None]
        return round(statistics.median(vals) / 1000.0, 3) if vals else None

    def f(x):
        return "-" if x is None else f"{x}"

    print(f"<!-- source: {args.in_} -->\n")
    if sizes:
        hdr = ("size", "prompt tok", "cold TTFT s", "warm TTFT s", "cached TTFT s",
               "encode cold s", "encode warm s", "encode cached s", "enc ms/tok",
               "prep cold s", "tower cold s")
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for w, h in sizes:
            tok = next((r["usage"].get("prompt_tokens") for r in sel(w, h, "cold") + sel(w, h, "warm")
                        if r.get("usage")), None)
            c, wm, cm = ttft(sel(w, h, "cold")), ttft(sel(w, h, "warm")), ttft(sel(w, h, "cached"))
            ec, ew, ev = enc(sel(w, h, "cold")), enc(sel(w, h, "warm")), enc(sel(w, h, "cached"))
            ep = enc(sel(w, h, "cold"), "vision_prep_ms")
            msr = "-" if not ((ec or ew) and tok) else f"{(ec or ew) * 1000.0 / tok:.2f}"
            px = "-" if not ec or not ep else f"{ec - ep:.3f}"
            print(f"| {w}x{h} | {f(tok)} | {f(c)} | {f(wm)} | {f(cm)} | {f(ec)} | {f(ew)} | {f(ev)} | {msr} | "
                  f"{f(ep)} | {px} |")
        print("\n* `size` - the deterministic synthetic photo's pixel dimensions; grids beyond the "
              "4096-row smart_resize cap shrink before the tower, which is why large sizes plateau.")
        print("* `prompt tok` - prompt tokens of the fresh request: the picture's visual rows plus "
              "roughly 60 text tokens.")
        print("* `cold TTFT s` - client-measured time to first token of a cache-busted image request "
              "after a 35 s GPU-idle gap: the first-sighting latency at idle clocks.")
        print("* `warm TTFT s` - the same picture bytes under a fresh case tag, back to back: the "
              "conversation cache busted, the row cache hit - a new conversation re-referencing a known picture.")
        print("* `cached TTFT s` - the cold request resent verbatim: a full conversation-prefix hit.")
        print("* `encode cold s` - the engine's self-reported `timings.vision_ms`, median of the cold "
              "legs: the tower's own cost for a first-sighting encode, full scope - the stb decode, "
              "the resize and the matrix products together, exactly what the `@raw` entry point pays.")
        print("* `encode warm s` - the same over warm legs: a row-cache memcpy, not an encode, for a picture already seen.")
        print("* `encode cached s` - the same over cached legs; equality with `encode warm` is the "
              "invariant that the prefix-hit path no longer re-encodes.")
        print("* `prep cold s` - `timings.vision_prep_ms`: the tower's decode+resize share of "
              "`encode cold`, split out inside the engine (`tk_vision_last_phase_ms`). Absent on "
              "engines predating the split, where the two columns below read `-`.")
        print("* `tower cold s` - `encode cold` minus `prep cold`: what an encoder fed "
              "already-resized pixels pays, the matched figure against engines that start from a "
              "device-side resized frame.\n")
        print("* `enc ms/tok` divides by prompt tokens (image rows plus ~60 text tokens); the "
              "engine's `VMS` stderr traces carry exact row counts when needed.\n")
    for ph, label in (("text-busted", "busted"), ("text-cold", "cold"), ("text-cached", "cached")):
        trs = [r for r in rows if r["phase"] == ph]
        if trs:
            print(f"text control ({label}): TTFT median {f(ttft(trs))} s"
                  + (f", prompt {trs[0]['usage'].get('prompt_tokens')} tok"
                     if trs and trs[0].get("usage") else ""))

    batch_phases = ("mt-turn1", "mt-interleave", "mt-turn2-text", "mt-interleave2", "mt-turn2-img2", "mt-collision",
                    "conc-solo-img1", "conc-solo-img2", "conc-txt1", "conc-img1", "conc-txt2", "conc-img2")
    if any(r["phase"] in batch_phases for r in rows):
        print("\n### Batch & interleaved multi-turn vision\n")
        bhdr = ("phase", "size", "prompt tok", "cached tok", "TTFT s", "total s", "vision ms", "parity")
        print("| " + " | ".join(bhdr) + " |")
        print("|" + "---|" * len(bhdr))
        solo_hashes = {}
        for ph in ("conc-solo-img1", "conc-solo-img2"):
            m = [r for r in rows if r["phase"] == ph]
            if m:
                solo_hashes[ph] = m[-1].get("reply_sha256")
        for ph in batch_phases:
            ph_rows = [r for r in rows if r["phase"] == ph]
            if not ph_rows:
                continue
            last = ph_rows[-1]
            sz = f"{last['w']}x{last['h']}" if last.get("w") else "text"
            u = last.get("usage") or {}
            ptok = u.get("prompt_tokens")
            ctok = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            tt = ttft(ph_rows)
            tot = round(statistics.median([r["total_s"] for r in ph_rows if r.get("total_s")]), 2)
            vis_vals = [(r.get("timings") or {}).get("vision_ms") for r in ph_rows]
            vis_vals = [v for v in vis_vals if v is not None]
            vms = round(statistics.median(vis_vals), 1) if vis_vals else None
            par = "-"
            if ph == "conc-img1" and "conc-solo-img1" in solo_hashes:
                par = "PASS" if last.get("reply_sha256") == solo_hashes["conc-solo-img1"] else "FAIL"
            elif ph == "conc-img2" and "conc-solo-img2" in solo_hashes:
                par = "PASS" if last.get("reply_sha256") == solo_hashes["conc-solo-img2"] else "FAIL"
            print(f"| {ph} | {sz} | {f(ptok)} | {f(ctok)} | {f(tt)} | {f(tot)} | {f(vms)} | {par} |")
        print("\n* `phase` - step in the batch matrix: `mt-*` tests interleaved multi-turn slot reuse "
              "(Turn 1 image A, interleaved text, Turn 2 text-only, second interleave, Turn 2 with "
              "new image B, and identical-text/dims image B collision check); `conc-*` tests cold "
              "solo baselines against four staggered concurrent slots (two long texts plus two "
              "distinct images, `cache_prompt=false`).")
        print("* `size` - synthetic photo pixel dimensions (`text` for text-only interleaved or "
              "concurrent text legs).")
        print("* `prompt tok` - total prompt tokens reported by the server (`usage.prompt_tokens`), "
              "including any cached prefix tokens.")
        print("* `cached tok` - prefix tokens reused from KV/slot cache (`usage.prompt_tokens_details.cached_tokens`): "
              "expected >0 on `mt-turn2-*` and 0 on `mt-collision` (distinct `img_keys` must miss).")
        print("* `TTFT s` - client-measured time to first non-empty content or reasoning delta, "
              "median across samples in that phase.")
        print("* `total s` - client-measured end-to-end request duration from send to `[DONE]`, "
              "median across samples in that phase.")
        print("* `vision ms` - engine-reported `timings.vision_ms` (median): ~0 ms when cached/below "
              "`resume`, single-image encode cost on `mt-turn2-img2` (imgA skipped), and row-cache "
              "hit latency on `conc-img1`/`conc-img2` after their cold solo baselines.  Where the "
              "engine split it (`vision_prep_ms` in the same `timings`), the decode+resize share rides "
              "the jsonl for offline subtraction; the batch legs are row-cache paths and split rarely.")
        print("* `parity` - exact SHA-256 match of the full streamed reply (`reasoning_content` + "
              "`content`) between each concurrent `BPREFILL` image leg (`conc-img1`/`conc-img2`) "
              "and its greedy cold solo baseline (`conc-solo-img1`/`conc-solo-img2`).")
        if batch_summaries:
            bs = batch_summaries[-1]
            print(f"\nconcurrent 4-slot wall: {f(bs.get('conc_wall_s'))} s, "
                  f"parity img1={bs.get('conc_img1_parity')} img2={bs.get('conc_img2_parity')}")


def resolve_out(out):
    """--out may name the jsonl log, or a directory to hold the day's default one.
    `~` expands: os.path.abspath alone never did, which sent the report default
    globbing into a literal `$PWD/~/`."""
    out = os.path.expanduser(out)
    if out.endswith(os.sep) or os.path.isdir(out):
        return os.path.join(out, time.strftime("vsweep-%Y%m%d.jsonl"))
    return out


def main():
    ap = argparse.ArgumentParser(prog="vision_sweep", description=__doc__.splitlines()[0])
    ap.add_argument("--base", default=os.environ.get("TALUS_URL", BASE))
    ap.add_argument("--out", default=time.strftime("vsweep-%Y%m%d.jsonl"),
                    help="jsonl row log (append; images are written next to it) - or a directory "
                         "to hold the day's default one; ~ expands")
    ap.add_argument("--img-dir", default=None, help="where the synthetic PNGs live (default: beside --out)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="the full per-size sweep (baseline/cold/warm/cached)")
    p_run.add_argument("--only", default="", help="restrict sizes, e.g. '1024x1024,3840x2160'")
    c = sub.add_parser("control", help="matched-token text control + optional image replays")
    c.add_argument("--paras", type=int, default=41, help="paragraphs of the ~4080-token control prompt")
    c.add_argument("--replay", default="", help="sizes to re-measure cold/warm, e.g. '448x448,3840x2160'")
    b = sub.add_parser("batch", help="interleaved multi-turn slot-reuse + concurrent 4-slot BPREFILL")
    b.add_argument("--mt-size", default="512x512", help="image size WxH for interleaved multi-turn test")
    b.add_argument("--interleave-paras", type=int, default=12, help="paragraphs for interleaved text requests")
    b.add_argument("--thinking", action="store_true", help="keep reasoning enabled on multi-turn checks")
    b.add_argument("--conc-img1", default="768x768", help="first concurrent image size WxH")
    b.add_argument("--conc-img2", default="1024x512", help="second concurrent image size WxH")
    b.add_argument("--conc-paras1", type=int, default=35, help="paragraphs for first concurrent text slot")
    b.add_argument("--conc-paras2", type=int, default=29, help="paragraphs for second concurrent text slot")
    b.add_argument("--conc-max-tokens", type=int, default=200, help="max_tokens for concurrent 4-slot BPREFILL")
    r = sub.add_parser("report", help="aggregate a jsonl into the markdown table")
    r.add_argument("--in", dest="in_", default=None, help="default: newest vsweep-*.jsonl beside --out")
    args = ap.parse_args()
    args.out = resolve_out(args.out)
    if args.img_dir:
        args.img_dir = os.path.expanduser(args.img_dir)
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "control":
        cmd_control(args)
    elif args.cmd == "batch":
        cmd_batch(args)
    else:
        if args.in_ is None:
            near = os.path.dirname(os.path.abspath(args.out)) or "."
            found = glob.glob(os.path.join(near, "vsweep-*.jsonl"))
            if not found:
                sys.exit(f"vision_sweep: no vsweep-*.jsonl beside {args.out} - pass --in "
                         f"the row log explicitly")
            args.in_ = max(found, key=os.path.getmtime)
        else:
            args.in_ = os.path.expanduser(args.in_)
        cmd_report(args)


if __name__ == "__main__":
    main()
