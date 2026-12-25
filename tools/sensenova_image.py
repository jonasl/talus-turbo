#!/usr/bin/env python3
"""sensenova_image - interactive & one-shot CLI for SenseNova-Decision image APIs.

Stdlib-only Python 3 script that sends image requests (bbox, structured box, choice,
noul, score) to talus-server's POST /v1/decisions endpoint and prints the server response.

Examples:
  # One-shot object localization (native bbox):
  python3 tools/sensenova_image.py --image parcels.jpg --locate "the red parcel"

  # One-shot Structured JSON multipart upload (box):
  python3 tools/sensenova_image.py --image parcels.jpg --locate "the red parcel" --structured --multipart

  # One-shot multiple choice + noul:
  python3 tools/sensenova_image.py --image parcels.jpg \\
      --choice "Where is the red parcel?" --options left:Left middle:Middle right:Right \\
      --noul "There are three parcels on the belt."

  # Interactive REPL (loads image once, runs any number of queries):
  python3 tools/sensenova_image.py --image parcels.jpg
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

IMAGE_HEADER = "SenseNova-Danger-Zone-Images"


def sniff_fmt(path: Path) -> tuple[str, str]:
    ext = path.suffix.lower().lstrip(".")
    if ext == "png":
        return "png", "image/png"
    if ext == "webp":
        return "webp", "image/webp"
    return "jpeg", "image/jpeg"


def build_multipart(request_obj: dict, field: str, mime: str, data: bytes) -> tuple[bytes, str]:
    boundary = "----TalusImageCLI7MA4YWxkTrZu0gW"
    req_bytes = json.dumps(request_obj, ensure_ascii=False).encode("utf-8")
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="request"\r\n'
        f"Content-Type: application/json\r\n\r\n".encode("utf-8")
        + req_bytes
        + b"\r\n"
        + f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{field}"\r\n'
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
        + data
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    return body, f"multipart/form-data; boundary={boundary}"


def send_request(api: str, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> tuple[int, dict]:
    hdrs = {"Content-Type": content_type}
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(api.rstrip("/") + "/v1/decisions", data=body, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"detail": raw}


def parse_options(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for i, item in enumerate(items):
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip()] = v.strip()
        else:
            out[f"opt_{i}"] = item.strip()
    return out


def submit_image_questions(
    api: str,
    image_path: Path,
    raw_bytes: bytes,
    state_text: str,
    questions: dict,
    structured: bool,
    multipart: bool,
) -> tuple[int, dict]:
    fmt, mime = sniff_fmt(image_path)
    if structured:
        asset_id = "img_0"
        state_val = f"{asset_id}\n{state_text}".strip() if state_text else {"photo": asset_id}
        if multipart:
            payload = {
                "model": "SenseNova-Decision",
                "state": state_val,
                "assets": {asset_id: {"type": "image", "part": "image_file"}},
                "questions": questions,
            }
            body, ct = build_multipart(payload, "image_file", mime, raw_bytes)
        else:
            payload = {
                "model": "SenseNova-Decision",
                "state": state_val,
                "assets": {
                    asset_id: {
                        "type": "image",
                        "format": fmt,
                        "data_base64": base64.b64encode(raw_bytes).decode("ascii"),
                    }
                },
                "questions": questions,
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            ct = "application/json"
        return send_request(api, body, ct, {IMAGE_HEADER: "true"})

    data_url = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
    state_val = f"<image>\n{state_text}".strip() if state_text else "<image>"
    payload = {"state": state_val, "images": [data_url], "questions": questions}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return send_request(api, body, "application/json")


def run_repl(api: str, image_path: Path, raw_bytes: bytes, structured: bool, multipart: bool) -> int:
    print(f"Loaded {image_path} ({len(raw_bytes):,} bytes) -> {api}/v1/decisions")
    print("Commands:")
    print("  locate <object description>")
    print("  noul <true/false statement>")
    print("  choice <question> | key1:desc1 | key2:desc2 [| ...]")
    print("  score <question> | level0 | level1 [| ...]")
    print("  quit")
    while True:
        try:
            line = input("\nimage> ").strip()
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
        if cmd in ("locate", "box", "bbox") and rest:
            q = {"type": "box" if structured else "bbox", "instructions": rest}
            if not structured:
                q["image"] = 0
            qs = {"object": q}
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
            print("Unrecognized command. Try: locate <object> | noul <stmt> | choice <q> | k:v | k2:v2")
            continue

        st, res = submit_image_questions(api, image_path, raw_bytes, "", qs, structured, multipart)
        print(f"HTTP {st}")
        print(json.dumps(res, indent=2, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://127.0.0.1:18777", help="Base URL of talus-server")
    ap.add_argument("--image", required=True, type=Path, help="Local JPEG/PNG image path")
    ap.add_argument("--state", default="", help="Optional extra text context in state")
    ap.add_argument("--locate", help="Object description for bbox/box localization")
    ap.add_argument("--choice", help="Multiple-choice question instructions")
    ap.add_argument("--options", nargs="+", help="Choice options as key:description pairs")
    ap.add_argument("--noul", help="True/false proposition to evaluate")
    ap.add_argument("--score", help="Ordinal scoring instructions")
    ap.add_argument("--levels", nargs="+", help="Ordered rubric levels for --score")
    ap.add_argument("--structured", action="store_true", help="Send Structured JSON (with SenseNova-Danger-Zone-Images: true)")
    ap.add_argument("--multipart", action="store_true", help="Upload image via multipart/form-data (implies --structured)")
    ap.add_argument("--interactive", action="store_true", help="Run interactive REPL")
    args = ap.parse_args()

    if not args.image.is_file():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 2
    raw_bytes = args.image.read_bytes()
    structured = args.structured or args.multipart

    questions: dict = {}
    if args.locate:
        q: dict = {"type": "box" if structured else "bbox", "instructions": args.locate}
        if not structured:
            q["image"] = 0
        questions["object"] = q
    if args.choice:
        if not args.options or len(args.options) < (1 if structured else 2):
            print("--choice requires --options", file=sys.stderr)
            return 2
        questions["choice"] = {
            "type": "choice",
            "instructions": args.choice,
            "criteria": parse_options(args.options),
        }
    if args.noul:
        questions["noul"] = {"type": "noul", "instructions": args.noul}
    if args.score:
        if not args.levels or len(args.levels) < (1 if structured else 2):
            print("--score requires --levels", file=sys.stderr)
            return 2
        questions["score"] = {
            "type": "score",
            "instructions": args.score,
            "criteria": args.levels,
        }

    if args.interactive or not questions:
        return run_repl(args.api, args.image, raw_bytes, structured, args.multipart)

    st, res = submit_image_questions(args.api, args.image, raw_bytes, args.state, questions, structured, args.multipart)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if st == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
