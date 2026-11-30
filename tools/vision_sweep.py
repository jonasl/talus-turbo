#!/usr/bin/env python3
"""vision_sweep - per-size vision encode time and TTFT against a live talus-server.

The table the engine's own numbers tell: since the `vision_ms` plumbing landed (the engine
speaks a `VMS` protocol line per request and the server surfaces `timings.vision_ms` on the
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
  python3 tools/vision_sweep.py --out vsweep-20261129.jsonl report --in vsweep-20261129.jsonl
"""

import argparse
import base64
import glob
import json
import os
import random
import statistics
import sys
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
    (512, 512),
    (1024, 1024),
    (1280, 720),
    (1920, 1080),    # common desktop/video
    (2560, 1440),
    (3840, 2160),    # 4K
    (4096, 4096),
    (6000, 4000),    # above smart_resize bound -> expect saturation
]


def make_photo(w, h, seed, path):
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
        c0 = tuple((i * 37 + k * 91) % 256 for k in range(3))
        c1 = tuple((i * 91 + k * 47 + 140) % 256 for k in range(3))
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
    out = {"ttft_s": None, "total_s": None, "usage": None, "timings": None, "text": "", "err": None}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, r as f:
            buf = b""
            text = []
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
                            piece = d.get("content") or d.get("reasoning_content") or ""
                            if piece and out["ttft_s"] is None:
                                out["ttft_s"] = time.monotonic() - t0
                            text.append(piece)
                        if j.get("usage"):
                            out["usage"] = j["usage"]
                        if j.get("timings"):
                            out["timings"] = j["timings"]
            out["total_s"] = time.monotonic() - t0
            out["text"] = "".join(text)[:120]
    except Exception as e:  # noqa: BLE001 - the sweep reports, it does not crash
        out["err"] = f"{type(e).__name__}: {e}"
        out["total_s"] = time.monotonic() - t0
    return out


class Log:
    def __init__(self, path, base):
        self.path, self.base = path, base

    def phase(self, w, h, phase, body):
        r = post_stream(self.base, body)
        row = {"w": w, "h": h, "phase": phase, "ts": time.strftime("%H:%M:%S")}
        row.update(r)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        ttft = r["ttft_s"]
        vis = (r.get("timings") or {}).get("vision_ms")
        print(f"{w}x{h} {phase:8s} ttft={'' if ttft is None else format(ttft * 1000, '.0f') + ' ms':>9s} "
              f"vision_ms={'' if vis is None else format(vis, '.1f'):>8s} "
              f"prompt_n={'' if not r['usage'] else r['usage'].get('prompt_tokens')} err={r['err']}", flush=True)
        return r

    def row(self, **kw):
        with open(self.path, "a") as f:
            f.write(json.dumps(kw) + "\n")


def photo_b64(img_dir, w, h):
    path = make_photo(w, h, (w * 7919 + h) % 99991, os.path.join(img_dir, f"vsweep-{w}x{h}.png"))
    return base64.b64encode(open(path, "rb").read()).decode()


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

        def med_v(rows):
            vals = [(r.get("timings") or {}).get("vision_ms") for r in rows]
            vals = [v for v in vals if v]
            return round(statistics.median(vals), 1) if vals else None

        log.row(w=w, h=h, kind="summary",
                cold_ms=med([cold]), warm_ms=med(warms), cached_ms=med(cached),
                cold_vision_ms=med_v([cold]), warm_vision_ms=med_v(warms), cached_vision_ms=med_v(cached),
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


# report accepts the phase names of the current tool and the historical files alike
ALIAS = {"busted": "cold", "cold2": "cold", "warm2": "warm",
         "text4k-warm": "text-busted", "text4k-cold": "text-cold", "text4k-cached": "text-cached"}


def cmd_report(args):
    rows = []
    for line in open(args.in_):
        if line.strip().startswith("{"):
            r = json.loads(line)
            if r.get("phase"):
                r["phase"] = ALIAS.get(r["phase"], r["phase"])
                rows.append(r)
    rows = [r for r in rows if not r.get("err")]
    sizes, seen = [], set()
    for r in rows:
        k = (r["w"], r["h"])
        if k not in seen and r["w"]:
            seen.add(k)
            sizes.append(k)

    def sel(w, h, ph):
        return [r for r in rows if r.get("w") == w and r.get("h") == h and r["phase"] == ph]

    def ttft(ph_rows):
        vals = [r["ttft_s"] for r in ph_rows if r.get("ttft_s")]
        return round(statistics.median(vals), 2) if vals else None

    def enc(ph_rows):
        vals = [(r.get("timings") or {}).get("vision_ms") for r in ph_rows]
        vals = [v for v in vals if v]
        return round(statistics.median(vals) / 1000.0, 3) if vals else None

    def f(x):
        return "-" if x is None else f"{x}"

    print(f"<!-- source: {args.in_} -->\n")
    hdr = ("size", "prompt tok", "cold TTFT s", "warm TTFT s", "cached TTFT s",
           "encode cold s", "encode warm s", "encode cached s", "enc ms/tok*")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for w, h in sizes:
        tok = next((r["usage"].get("prompt_tokens") for r in sel(w, h, "cold") + sel(w, h, "warm")
                    if r.get("usage")), None)
        c, wm, cm = ttft(sel(w, h, "cold")), ttft(sel(w, h, "warm")), ttft(sel(w, h, "cached"))
        ec, ew, ev = enc(sel(w, h, "cold")), enc(sel(w, h, "warm")), enc(sel(w, h, "cached"))
        msr = "-" if not ((ec or ew) and tok) else f"{(ec or ew) * 1000.0 / tok:.2f}"
        print(f"| {w}x{h} | {f(tok)} | {f(c)} | {f(wm)} | {f(cm)} | {f(ec)} | {f(ew)} | {f(ev)} | {msr} |")
    print("\n* `enc ms/tok` divides by prompt tokens (image rows plus ~60 text tokens); the "
          "engine's `VMS` stderr traces carry exact row counts when needed.\n")
    for ph, label in (("text-busted", "busted"), ("text-cold", "cold"), ("text-cached", "cached")):
        trs = [r for r in rows if r["phase"] == ph]
        if trs:
            print(f"text control ({label}): TTFT median {f(ttft(trs))} s"
                  + (f", prompt {trs[0]['usage'].get('prompt_tokens')} tok"
                     if trs and trs[0].get("usage") else ""))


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
