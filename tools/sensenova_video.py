#!/usr/bin/env python3
"""sensenova_video - interactive & one-shot CLI for SenseNova-Decision video APIs.

Stdlib-only Python 3 script that sends video requests (temporal_grounding, choice,
noul, score) to talus-server's POST /v1/decisions endpoint and renders the response
plus an ASCII timeline bar for temporal grounding predictions.

Examples:
  # One-shot temporal event grounding:
  python3 tools/sensenova_video.py --video conveyor.mp4 \\
      --locate "From the moment the red parcel enters on the left until it exits on the right"

  # One-shot multiple choice + temporal grounding:
  python3 tools/sensenova_video.py --video conveyor.mp4 \\
      --choice "What order do the parcels appear?" \\
      --options blue_red_yellow:"Blue, red, yellow" red_blue_yellow:"Red, blue, yellow" \\
      --locate "The red parcel crossing the frame"

  # Interactive REPL (loads video once, runs any number of queries):
  python3 tools/sensenova_video.py --video conveyor.mp4
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def sniff_video_mime(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    if ext == "webm":
        return "video/webm"
    if ext == "mov":
        return "video/quicktime"
    if ext == "mkv":
        return "video/x-matroska"
    return "video/mp4"


def parse_options(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for i, item in enumerate(items):
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip()] = v.strip()
        else:
            out[f"opt_{i}"] = item.strip()
    return out


def render_timeline(start: float, end: float, duration: float, width: int = 44) -> str:
    if duration <= 0:
        return ""
    i0 = max(0, min(width - 1, int(round((start / duration) * width))))
    i1 = max(i0 + 1, min(width, int(round((end / duration) * width))))
    bar = "".join("#" if i0 <= i < i1 else "-" for i in range(width))
    return f"[{bar}] {start:.2f}s .. {end:.2f}s / {duration:.2f}s"


def post_video(api: str, video_entry: dict, state_text: str, questions: dict) -> tuple[int, dict]:
    payload = {
        "state": state_text,
        "videos": [video_entry],
        "questions": questions,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        api.rstrip("/") + "/v1/decisions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=240.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"detail": raw}


def print_result(st: int, res: dict) -> None:
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if st == 200 and isinstance(res.get("answers"), dict):
        for qid, ans in res["answers"].items():
            if ans.get("type") == "temporal_grounding":
                seg = ans.get("segment", [0.0, 0.0])
                dur = float(ans.get("duration", 0.0))
                iou = ans.get("confidence", 0.0)
                print(
                    f"\nTimeline ({qid}, IoU={iou:.3f}): "
                    f"{render_timeline(float(seg[0]), float(seg[1]), dur)}",
                    file=sys.stderr,
                )


def run_repl(api: str, video_label: str, video_entry: dict) -> int:
    print(f"Loaded {video_label} -> {api}/v1/decisions")
    print("Commands:")
    print("  locate <event description>")
    print("  noul <true/false statement>")
    print("  choice <question> | key1:desc1 | key2:desc2 [| ...]")
    print("  score <question> | level0 | level1 [| ...]")
    print("  quit")
    while True:
        try:
            line = input("\nvideo> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("quit", "exit", "q"):
            return 0
        cmd, _, rest = line.partition(" ")
        cmd = cmd.lower()
        rest = rest.strip()
        if cmd in ("locate", "tg", "event") and rest:
            qs = {"event": {"type": "temporal_grounding", "video": 0, "instructions": rest}}
        elif cmd in ("noul", "predicate") and rest:
            qs = {"statement": {"type": "noul", "instructions": rest}}
        elif cmd == "choice" and "|" in rest:
            parts = [p.strip() for p in rest.split("|")]
            qs = {
                "choice": {
                    "type": "choice",
                    "instructions": parts[0],
                    "criteria": parse_options(parts[1:]),
                }
            }
        elif cmd == "score" and "|" in rest:
            parts = [p.strip() for p in rest.split("|")]
            qs = {
                "score": {
                    "type": "score",
                    "instructions": parts[0],
                    "criteria": parts[1:],
                }
            }
        else:
            print("Unrecognized command. Try: locate <event> | noul <stmt> | choice <q> | k:v | k2:v2")
            continue

        st, res = post_video(api, video_entry, "", qs)
        print_result(st, res)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://127.0.0.1:18777", help="Base URL of talus-server")
    ap.add_argument("--video", required=True, type=Path, help="Local video path (MP4/MOV/WEBM/MKV)")
    ap.add_argument(
        "--server-path",
        action="store_true",
        help="Send --video as a server-side path instead of base64 data URL",
    )
    ap.add_argument("--state", default="", help="Optional extra text context in state")
    ap.add_argument("--locate", help="Event description for temporal_grounding")
    ap.add_argument("--choice", help="Multiple-choice question instructions")
    ap.add_argument("--options", nargs="+", help="Choice options as key:description pairs")
    ap.add_argument("--noul", help="True/false proposition to evaluate")
    ap.add_argument("--score", help="Ordinal scoring instructions")
    ap.add_argument("--levels", nargs="+", help="Ordered rubric levels for --score")
    ap.add_argument("--interactive", action="store_true", help="Run interactive REPL")
    args = ap.parse_args()

    if args.server_path:
        video_entry = {"path": str(args.video)}
        label = f"server path {args.video}"
    else:
        if not args.video.is_file():
            print(f"Video not found: {args.video}", file=sys.stderr)
            return 2
        raw = args.video.read_bytes()
        mime = sniff_video_mime(args.video)
        video_entry = {"data": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"}
        label = f"{args.video} ({len(raw):,} bytes)"

    questions: dict = {}
    if args.locate:
        questions["event"] = {"type": "temporal_grounding", "video": 0, "instructions": args.locate}
    if args.choice:
        if not args.options or len(args.options) < 2:
            print("--choice requires at least two --options", file=sys.stderr)
            return 2
        questions["choice"] = {
            "type": "choice",
            "instructions": args.choice,
            "criteria": parse_options(args.options),
        }
    if args.noul:
        questions["noul"] = {"type": "noul", "instructions": args.noul}
    if args.score:
        if not args.levels or len(args.levels) < 2:
            print("--score requires at least two --levels", file=sys.stderr)
            return 2
        questions["score"] = {
            "type": "score",
            "instructions": args.score,
            "criteria": args.levels,
        }

    if args.interactive or not questions:
        return run_repl(args.api, label, video_entry)

    st, res = post_video(args.api, video_entry, args.state, questions)
    print_result(st, res)
    return 0 if st == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
