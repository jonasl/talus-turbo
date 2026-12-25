#!/usr/bin/env python3
"""sensenova_bench - API smoke test and latency/throughput benchmark suite for SenseNova-Decision.

Stdlib-only Python 3 harness targeting talus-server's SenseNova-Decision endpoints
(/v1/decisions, /v1/systemone, /v1/decide, /docs, /health).

Examples:
  # Against an already-running talus-server:
  python3 tools/sensenova_bench.py smoke --api http://127.0.0.1:18777 \\
      --image /tmp/opencode/sensenova-test/assets/parcels.jpg \\
      --video /tmp/opencode/sensenova-test/assets/conveyor.mp4

  python3 tools/sensenova_bench.py suite --api http://127.0.0.1:18777 \\
      --image /tmp/opencode/sensenova-test/assets/parcels.jpg \\
      --video /tmp/opencode/sensenova-test/assets/conveyor.mp4 \\
      --reps 5 --json-out /tmp/opencode/sensenova_bench.json

  # Or auto-launch talus-server for the duration of the run:
  python3 tools/sensenova_bench.py suite --launch \\
      --model /home/jlo/hf/sensenova/SenseNova-Decision-4B-GGUF-Q8/SenseNova-Decision-4B-Q8_0.gguf \\
      --mmproj /home/jlo/hf/sensenova/SenseNova-Decision-4B-GGUF-Q8/mmproj-SenseNova-Decision-4B-F16.gguf \\
      --image /tmp/opencode/sensenova-test/assets/parcels.jpg \\
      --video /tmp/opencode/sensenova-test/assets/conveyor.mp4
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_HEADER = "SenseNova-Danger-Zone-Images"

PARAGRAPH = (
    "Parcel manifest record: outer carton intact, barcode legible, weight 2.4 kg, "
    "origin hub Shanghai, manifest destination Hangzhou, printed shipping label "
    "destination Suzhou. Automated scanner flagged a city mismatch on belt 4B prior "
    "to dispatch; operator logged the discrepancy and held the parcel at inspection."
)

# 16x16 valid PNG for zero-asset structured/multipart checks when --image is omitted.
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHElEQVR4nGP4TyJgoKcGBgbs"
    "aFQDfTUQB4aDBgDAen2fpitsVAAAAABJRU5ErkJggg=="
)


def http_req(
    base: str,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict, float]:
    url = base.rstrip("/") + path
    hdrs = dict(headers or {})
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, json.loads(raw.decode("utf-8")), ms
    except urllib.error.HTTPError as e:
        raw = e.read()
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:
            parsed = {"raw": raw.decode("utf-8", errors="replace")}
        return e.code, parsed, ms


def post_json(
    base: str,
    path: str,
    payload: dict,
    headers: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict, float]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return http_req(base, "POST", path, data, hdrs, timeout=timeout)


def build_multipart(request_obj: dict, files: dict[str, tuple[str, bytes]]) -> tuple[bytes, str]:
    boundary = "----TalusBenchBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []
    req_bytes = json.dumps(request_obj, ensure_ascii=False).encode("utf-8")
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="request"\r\n'
        f"Content-Type: application/json\r\n\r\n".encode("utf-8")
        + req_bytes
        + b"\r\n"
    )
    for field, (mime, data) in files.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field}"; filename="{field}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def sniff_mime(path: Path, kind: str) -> str:
    ext = path.suffix.lower().lstrip(".")
    if kind == "image":
        return "image/png" if ext == "png" else "image/jpeg"
    if ext == "webm":
        return "video/webm"
    if ext == "mov":
        return "video/quicktime"
    return "video/mp4"


def data_url_for(path: Path, kind: str) -> str:
    mime = sniff_mime(path, kind)
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def detect_rocm_libs() -> str:
    candidates = [
        "/home/jlo/.venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_core/lib",
        "/home/jlo/.venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_libraries/lib",
        "/home/jlo/.venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_devel/lib",
        "/opt/rocm/lib",
    ]
    found = [p for p in candidates if Path(p).is_dir()]
    return ":".join(found)


@contextmanager
def maybe_launch_server(args):
    if not args.launch:
        yield args.api
        return
    if not args.model:
        raise SystemExit("--launch requires --model PATH.gguf")
    port = args.port
    cli_bin = ROOT / "rust/target/release/talus-cli"
    srv_bin = ROOT / "rust/target/release/talus-server"
    build_dir = ROOT / "build"
    if not cli_bin.is_file() or not srv_bin.is_file():
        raise SystemExit("Release binaries missing; run `cd rust && cargo build --release -p talus-cli -p talus-server`")

    cli_args = ["--model", str(args.model), "--serve"]
    if args.mmproj:
        cli_args.extend(["--mmproj", str(args.mmproj)])
    if args.max_ctx:
        cli_args.extend(["--max-context", str(args.max_ctx)])

    rocm = detect_rocm_libs()
    ld_path = f"{build_dir}:{rocm}" if rocm else str(build_dir)
    cfg = {
        "host": "127.0.0.1",
        "port": port,
        "model_name": "SenseNova-Decision",
        "exe": str(cli_bin),
        "tokenizer": str(args.model),
        "args": cli_args,
        "warmup_tokens": 0,
        "env": {
            "LD_LIBRARY_PATH": ld_path,
            "TALUS_KERNELS_LIB": str(build_dir / "libtalus_kernels_common.so"),
        },
    }
    with tempfile.TemporaryDirectory(prefix="talus-sn-bench-") as tmp:
        cfg_path = Path(tmp) / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        proc = subprocess.Popen(
            [str(srv_bin), "--config", str(cfg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(120):
                try:
                    st, _, _ = http_req(base, "GET", "/health", timeout=2.0)
                    if st == 200:
                        break
                except Exception:
                    pass
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise SystemExit(f"talus-server exited during startup:\n{out}")
                time.sleep(0.5)
            else:
                raise SystemExit("talus-server did not become healthy within 60s")
            yield base
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def summarize(latencies_ms: list[float], input_tokens: int) -> dict:
    s = sorted(latencies_ms)
    n = len(s)
    p50 = statistics.median(s)
    p95 = s[min(n - 1, int(0.95 * (n - 1)))]
    mean = statistics.mean(s)
    tok_s = (input_tokens / (p50 / 1000.0)) if p50 > 0 else 0.0
    return {
        "n": n,
        "input_tokens": input_tokens,
        "min_ms": round(s[0], 2),
        "p50_ms": round(p50, 2),
        "mean_ms": round(mean, 2),
        "p95_ms": round(p95, 2),
        "max_ms": round(s[-1], 2),
        "p50_tok_per_s": round(tok_s, 1),
    }


def run_smoke(base: str, image_path: Path | None, video_path: Path | None) -> int:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str):
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. /health, /docs, 405 on GET /v1/decisions
    st, body, ms = http_req(base, "GET", "/health")
    check("GET /health", st == 200, f"HTTP {st} ({ms:.1f} ms)")

    st, docs, ms = http_req(base, "GET", "/docs")
    check("GET /docs", st == 200 and docs.get("openapi") == "3.1.0", f"HTTP {st}, openapi={docs.get('openapi')}")

    st, _, _ = http_req(base, "GET", "/v1/decisions")
    check("GET /v1/decisions -> 405", st == 405, f"HTTP {st}")

    # 2. Structured text (choice + noul + score)
    text_payload = {
        "state": (
            "Order destination: Hangzhou. Shipping label destination: Suzhou. "
            "Operator printed a replacement label for Hangzhou and scanned it to confirm match. "
            "No truck loading scan has been recorded yet."
        ),
        "questions": {
            "issue": {
                "type": "choice",
                "instructions": "What was the original issue?",
                "criteria": {
                    "barcode": "Unreadable barcode",
                    "address": "Destination mismatch between order and label",
                    "damage": "Damaged carton",
                },
            },
            "loaded": {
                "type": "noul",
                "instructions": "The parcel has already been loaded onto a delivery truck.",
            },
            "verification": {
                "type": "score",
                "instructions": "Score the remediation progress.",
                "criteria": [
                    "Identified the mismatch",
                    "Printed a new label but did not check it",
                    "Scanned the new label and confirmed the city matches the order",
                ],
            },
        },
    }
    st, res, ms = post_json(base, "/v1/decisions", text_payload)
    ans = res.get("answers", {})
    ok_text = (
        st == 200
        and ans.get("issue", {}).get("choice") == "address"
        and ans.get("loaded", {}).get("noul", 1.0) < 0.2
        and ans.get("verification", {}).get("score", 0.0) > 1.5
    )
    check(
        "POST /v1/decisions (text choice+noul+score)",
        ok_text,
        f"HTTP {st} ({ms:.1f} ms), issue={ans.get('issue', {}).get('choice')}, "
        f"loaded={ans.get('loaded', {}).get('noul')}, verification={ans.get('verification', {}).get('score')}",
    )

    # 3. Alias /v1/systemone + legacy /v1/decide
    st, res, ms = post_json(
        base,
        "/v1/decide",
        {
            "state": "Urgent: Your account is suspended. Click here to verify your password immediately.",
            "question": "Classify this email",
            "options": ["Normal personal email", "Phishing attempt", "Shipping notification"],
        },
    )
    check(
        "POST /v1/decide (legacy shorthand)",
        st == 200 and res.get("choice") == "option_1" and res.get("choice_index") == 1,
        f"HTTP {st} ({ms:.1f} ms), choice={res.get('choice')}, probs={res.get('probabilities')}",
    )

    # 4. Danger-zone header guard (400 without header) + multipart structured box
    img_bytes = image_path.read_bytes() if image_path else base64.b64decode(TINY_PNG_B64)
    img_mime = sniff_mime(image_path, "image") if image_path else "image/png"
    mp_req = {
        "model": "SenseNova-Decision",
        "state": {"photo": "img_0"},
        "assets": {"img_0": {"type": "image", "part": "photo_file"}},
        "questions": {"parcel": {"type": "box", "instructions": "the red parcel"}},
    }
    mp_body, mp_ct = build_multipart(mp_req, {"photo_file": (img_mime, img_bytes)})
    st_no_hdr, _, _ = http_req(base, "POST", "/v1/decisions", mp_body, {"Content-Type": mp_ct})
    check("Structured box without danger-zone header -> 400", st_no_hdr == 400, f"HTTP {st_no_hdr}")

    st, res, ms = http_req(
        base,
        "POST",
        "/v1/decisions",
        mp_body,
        {"Content-Type": mp_ct, IMAGE_HEADER: "true"},
    )
    box = res.get("answers", {}).get("parcel", {}).get("box", {})
    ok_box = st == 200 and all(k in box for k in ("left", "top", "right", "bottom"))
    check(
        "POST /v1/decisions (multipart structured box)",
        ok_box,
        f"HTTP {st} ({ms:.1f} ms), box={box}, conf={res.get('answers', {}).get('parcel', {}).get('confidence')}",
    )

    # 5. Native image (choice + bbox) when --image supplied
    if image_path:
        img_payload = {
            "state": "<image>",
            "images": [data_url_for(image_path, "image")],
            "questions": {
                "position": {
                    "type": "choice",
                    "instructions": "Where is the red parcel?",
                    "criteria": {"left": "Left side", "middle": "Middle", "right": "Right side"},
                },
                "parcel": {"type": "bbox", "image": 0, "instructions": "the red parcel"},
            },
        }
        st, res, ms = post_json(base, "/v1/decisions", img_payload)
        ans = res.get("answers", {})
        bbox = ans.get("parcel", {}).get("bbox", {})
        check(
            "POST /v1/decisions (native image choice+bbox)",
            st == 200 and "x1" in bbox and ans.get("position", {}).get("choice") is not None,
            f"HTTP {st} ({ms:.1f} ms), pos={ans.get('position', {}).get('choice')}, bbox={bbox}, "
            f"iou={ans.get('parcel', {}).get('confidence')}",
        )

    # 6. Native video (choice + temporal_grounding) when --video supplied
    if video_path:
        vid_payload = {
            "state": "Conveyor belt carrying colored parcels.",
            "videos": [{"data": data_url_for(video_path, "video")}],
            "questions": {
                "sequence": {
                    "type": "choice",
                    "instructions": "In what order do the colored parcels cross the frame?",
                    "criteria": {
                        "red_blue_yellow": "Red, then blue, then yellow",
                        "blue_red_yellow": "Blue, then red, then yellow",
                        "yellow_red_blue": "Yellow, then red, then blue",
                    },
                },
                "red_parcel": {
                    "type": "temporal_grounding",
                    "video": 0,
                    "instructions": "From the moment the red parcel enters on the left until it exits on the right",
                },
            },
        }
        st, res, ms = post_json(base, "/v1/decisions", vid_payload, timeout=240.0)
        ans = res.get("answers", {})
        seg = ans.get("red_parcel", {}).get("segment")
        check(
            "POST /v1/decisions (native video choice+temporal_grounding)",
            st == 200 and isinstance(seg, list) and len(seg) == 2,
            f"HTTP {st} ({ms:.1f} ms), seq={ans.get('sequence', {}).get('choice')}, "
            f"segment={seg}, iou={ans.get('red_parcel', {}).get('confidence')}",
        )

    if failures:
        print(f"\nSMOKE FAILED ({len(failures)} failures)")
        return 1
    print("\nSMOKE PASSED")
    return 0


def run_suite(
    base: str,
    reps: int,
    text_paras: list[int],
    image_path: Path | None,
    video_path: Path | None,
    json_out: Path | None,
) -> int:
    report: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "api": base,
        "reps": reps,
        "benchmarks": {},
    }

    def bench_case(name: str, fn, n_reps: int) -> dict:
        # 1 warmup call (not counted) for steady-state cases unless n_reps == 1
        lats = []
        toks = 0
        for i in range(n_reps):
            st, res, ms = fn(i)
            if st != 200:
                raise RuntimeError(f"{name} failed with HTTP {st}: {res}")
            lats.append(ms)
            toks = int(res.get("usage", {}).get("input_tokens", 0))
        stats = summarize(lats, toks)
        report["benchmarks"][name] = stats
        print(
            f"{name:34s} | tok={stats['input_tokens']:6d} | "
            f"p50={stats['p50_ms']:7.1f} ms | min={stats['min_ms']:7.1f} | "
            f"p95={stats['p95_ms']:7.1f} | {stats['p50_tok_per_s']:7.1f} tok/s"
        )
        return stats

    print(
        f"{'Benchmark':34s} | {'Tokens':>10s} | {'p50':>11s} | {'min':>11s} | {'p95':>11s} | {'Throughput':>13s}"
    )
    print("-" * 105)

    # Warmup one tiny request so GPU clocks & allocator are warm.
    post_json(
        base,
        "/v1/decisions",
        {
            "state": "warmup",
            "questions": {
                "q": {"type": "choice", "criteria": {"a": "A", "b": "B"}}
            },
        },
    )

    # 1. Text length scaling (single choice question)
    for n_para in text_paras:
        state_text = "\n\n".join(f"[{k}] {PARAGRAPH}" for k in range(n_para))
        payload = {
            "state": state_text,
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Determine the parcel disposition based on the manifest.",
                    "criteria": {
                        "sort": "Sort as usual",
                        "review": "Send for manual review",
                        "repack": "Repack damaged carton",
                    },
                }
            },
        }
        bench_case(
            f"text_choice_{n_para}p",
            lambda _, p=payload: post_json(base, "/v1/decisions", p),
            reps,
        )

    # 2. Multi-question fanout (1 vs 3 vs 5 questions on ~1K-token shared state)
    shared_state = "\n\n".join(f"[{k}] {PARAGRAPH}" for k in range(16))
    for n_q in (1, 3, 5):
        qs = {}
        for j in range(n_q):
            if j % 3 == 0:
                qs[f"q{j}"] = {
                    "type": "choice",
                    "instructions": f"Question {j}: pick parcel route.",
                    "criteria": {"sort": "Sort", "review": "Review", "repack": "Repack"},
                }
            elif j % 3 == 1:
                qs[f"q{j}"] = {
                    "type": "noul",
                    "instructions": f"Question {j}: the parcel has a city mismatch.",
                }
            else:
                qs[f"q{j}"] = {
                    "type": "score",
                    "instructions": f"Question {j}: rate severity.",
                    "criteria": ["None", "Minor", "Major"],
                }
        payload = {"state": shared_state, "questions": qs}
        bench_case(
            f"text_multi_q{n_q}",
            lambda _, p=payload: post_json(base, "/v1/decisions", p),
            reps,
        )

    # 3. Image cold vs warm (VisionRowCache) + structured multipart box
    if image_path:
        raw_img = image_path.read_bytes()
        url_img = data_url_for(image_path, "image")
        img_payload = {
            "state": "<image>",
            "images": [url_img],
            "questions": {
                "position": {
                    "type": "choice",
                    "instructions": "Where is the red parcel?",
                    "criteria": {"left": "Left", "middle": "Middle", "right": "Right"},
                },
                "parcel": {"type": "bbox", "image": 0, "instructions": "the red parcel"},
            },
        }
        # Cold (1st encode of this image)
        bench_case("image_choice_bbox_cold", lambda _: post_json(base, "/v1/decisions", img_payload), 1)
        # Warm (VisionRowCache hits)
        bench_case("image_choice_bbox_warm", lambda _: post_json(base, "/v1/decisions", img_payload), reps)

        mp_req = {
            "model": "SenseNova-Decision",
            "state": {"photo": "p0"},
            "assets": {"p0": {"type": "image", "part": "f0"}},
            "questions": {"parcel": {"type": "box", "instructions": "the red parcel"}},
        }
        mp_body, mp_ct = build_multipart(mp_req, {"f0": (sniff_mime(image_path, "image"), raw_img)})
        bench_case(
            "image_multipart_box_warm",
            lambda _: http_req(
                base,
                "POST",
                "/v1/decisions",
                mp_body,
                {"Content-Type": mp_ct, IMAGE_HEADER: "true"},
            ),
            reps,
        )

    # 4. Video cold vs warm (ffmpeg + 2-frame temporal ViT pairs + choice + temporal_grounding)
    if video_path:
        vid_payload = {
            "state": "Conveyor belt carrying colored parcels.",
            "videos": [{"data": data_url_for(video_path, "video")}],
            "questions": {
                "sequence": {
                    "type": "choice",
                    "instructions": "Order of colored parcels?",
                    "criteria": {
                        "red_blue_yellow": "Red, blue, yellow",
                        "blue_red_yellow": "Blue, red, yellow",
                        "yellow_red_blue": "Yellow, red, blue",
                    },
                },
                "red_parcel": {
                    "type": "temporal_grounding",
                    "video": 0,
                    "instructions": "From the moment the red parcel enters on the left until it exits on the right",
                },
            },
        }
        bench_case("video_choice_tg_cold", lambda _: post_json(base, "/v1/decisions", vid_payload, timeout=240.0), 1)
        bench_case(
            "video_choice_tg_warm",
            lambda _: post_json(base, "/v1/decisions", vid_payload, timeout=240.0),
            max(2, min(reps, 3)),
        )

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved benchmark report to {json_out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--api", default="http://127.0.0.1:18777", help="Base URL of running talus-server")
        p.add_argument("--launch", action="store_true", help="Auto-launch talus-server for this run")
        p.add_argument("--model", type=Path, help="GGUF path when using --launch")
        p.add_argument("--mmproj", type=Path, help="mmproj GGUF path when using --launch")
        p.add_argument("--port", type=int, default=18781, help="Port when using --launch")
        p.add_argument("--max-ctx", type=int, default=0, help="Optional --max-context when using --launch")
        p.add_argument("--image", type=Path, help="Sample image path (JPEG/PNG)")
        p.add_argument("--video", type=Path, help="Sample video path (MP4)")

    p_smoke = sub.add_parser("smoke", help="Verify all 5 SenseNova-Decision tasks & API contracts")
    add_common(p_smoke)

    p_suite = sub.add_parser("suite", help="Run latency and throughput benchmark suite")
    add_common(p_suite)
    p_suite.add_argument("--reps", type=int, default=5, help="Repetitions per steady-state benchmark")
    p_suite.add_argument(
        "--text-paras",
        default="1,16,64,128",
        help="Comma-separated paragraph counts for text scaling (~250 to ~8K tokens)",
    )
    p_suite.add_argument("--json-out", type=Path, help="Write JSON results to this file")

    args = ap.parse_args()
    with maybe_launch_server(args) as base:
        if args.cmd == "smoke":
            return run_smoke(base, args.image, args.video)
        paras = [int(x) for x in args.text_paras.split(",") if x.strip()]
        return run_suite(base, args.reps, paras, args.image, args.video, args.json_out)


if __name__ == "__main__":
    sys.exit(main())
