#!/usr/bin/env python3
"""vision_selftest_video - the talus-vision-selftest --video seam (docs/VIDEO.md V5).

The C++ selftest host has no subprocess capability (its dialect loads
images, not videos), so the seam lives here, the way vision_prep_parity
drives the same binary: extract the video's frames with ffmpeg - the
same uniform policy V1 uses, on a tmpfs-first scratch dir - then run
`talus-vision-selftest --cpu-oracle` on each frame and report the
per-frame float32-oracle parity.  The point is the consumption proof:
every frame of the video group encodes to a valid SVE1 record at oracle
parity - nothing else.

  python3 tools/vision_selftest_video.py --video clip.mp4 \
      --selftest build/talus-vision-selftest --mmproj <mmproj.gguf> \
      [--frames 2] [--keep]
"""

import argparse
import os
import shutil
import subprocess
import sys
import time


def scratch(prefix):
    # the zero-disk decision (docs/VIDEO.md): tmpfs-first scratch, the
    # temp *files* still need seekability, RAM-backed is fine.
    base = "/dev/shm" if os.path.exists("/dev/shm") else "/tmp"
    d = f"{base}/{prefix}-{int(time.monotonic() * 1000)}"
    os.makedirs(d, exist_ok=True)
    return d


def extract_frames(video, work, n, ffmpeg, ffprobe):
    """The V1 uniform policy: probe the duration, then fps = n / duration
    so the -frames:v cap lands exactly n frames, in read-back order."""
    p = subprocess.run([ffprobe, "-v", "error", "-show_entries",
                        "format=duration", "-of", "default=nw=1:nk=1", video],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"vision_selftest_video: ffprobe failed: {p.stderr}")
    dur = float(p.stdout.strip())
    if dur <= 0:
        raise SystemExit(f"vision_selftest_video: video has no duration: {video}")
    p = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", video,
                        "-vf", f"fps={n / dur}", "-frames:v", str(n),
                        f"{work}/f_%03d.jpg"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"vision_selftest_video: ffmpeg failed: {p.stderr}")
    return [f"{work}/f_{i:03d}.jpg" for i in range(1, n + 1)]


def run_frame(selftest, mmproj, frame, out, sdk_lib=None):
    env = dict(os.environ)
    if sdk_lib:  # colon-separated dirs, prepended left-to-right
        for lib_dir in sdk_lib.split(":"):
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:" + env.get("LD_LIBRARY_PATH", "")
    if "ROCM_SDK" in env:  # the venv-shipped ROCm SDK keeps its libs under <sdk>/lib
        env["LD_LIBRARY_PATH"] = f"{env['ROCM_SDK']}/lib:" + env.get("LD_LIBRARY_PATH", "")
    return subprocess.run([selftest, "--mmproj", mmproj, "--cpu-oracle", frame, out],
                          env=env, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", required=True, help="the video to prove the frame-group consumption on")
    ap.add_argument("--selftest", required=True, help="path to talus-vision-selftest")
    ap.add_argument("--mmproj", required=True, help="mmproj GGUF that sets the tower geometry")
    ap.add_argument("--frames", type=int, default=2, help="frame count for the seam (default 2)")
    ap.add_argument("--ffmpeg", default="/usr/bin/ffmpeg")
    ap.add_argument("--ffprobe", default="/usr/bin/ffprobe")
    ap.add_argument("--sdk-lib", default=None,
                    help="ROCm SDK lib dir to prepend to LD_LIBRARY_PATH (the venv-shipped one)")
    ap.add_argument("--work", default=None, help="scratch dir (default: tmpfs-first)")
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
    a = ap.parse_args()

    if not os.path.exists(a.video):
        raise SystemExit(f"vision_selftest_video: video not found: {a.video}")
    work = a.work if a.work else scratch("talus-selftest-video")
    frames = extract_frames(a.video, work, a.frames, a.ffmpeg, a.ffprobe)

    fails = 0
    for frame in frames:
        out = f"{frame}.sve"
        p = run_frame(a.selftest, a.mmproj, frame, out, a.sdk_lib)
        if p.returncode != 0 or not os.path.exists(out):
            sys.stderr.write(p.stdout + p.stderr)
            print(f"FAIL  {os.path.basename(frame)}  selftest rc {p.returncode}")
            fails += 1
            continue
        # the oracle line: `selftest: vs float32 oracle: max |diff| X at row Y (|gold| Z)`
        line = [l for l in p.stdout.splitlines() if "vs float32 oracle" in l]
        if not line:
            print(f"FAIL  {os.path.basename(frame)}  no oracle line in the record")
            fails += 1
            continue
        diff = line[0].split("max |diff| ")[1].split(" ")[0]
        print(f"PASS  {os.path.basename(frame)}  max |diff| {diff}")

    if not a.keep and not a.work:
        shutil.rmtree(work, ignore_errors=True)
    print(f"vision_selftest_video: {len(frames)} frames, {fails} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())