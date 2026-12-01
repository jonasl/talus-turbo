#!/usr/bin/env python3
"""vision_prep_parity - bit-exactness gate for the threaded image_prep resize.

image_prep's stages (both resample passes, the pad copy, the CHW normalise) partition only INDEPENDENT
output elements - rows and pixels - so any thread split must leave every element's fixed-point or float
inner accumulation in the same order as the serial code.  This harness proves it: it generates a
deterministic corpus of pictures, dumps each one's smart_resize'd RGB8 through
`talus-vision-selftest --emit-pixels` at STRATA_VISION_THREADS=1 (the serial control arm, which is the
pre-threading code path verbatim), and byte-compares it against every other thread count.  A single
differing byte is a partitioning bug, not a tolerance question.

  TARGETS=talus-vision-selftest ./build.sh  # or cmake --build build --target talus-vision-selftest
  python3 tools/vision_prep_parity.py --selftest build/talus-vision-selftest \
      --mmproj ~/.local/share/.../mmproj-<pack>.gguf [--threads 2,3,7,13] [--keep]

No third-party deps: the corpus is stdlib-written 24-bit BMPs (stb_image decodes BMP), generated from a
fixed seed so shapes and content reproduce across runs and machines.
"""
import argparse
import filecmp
import os
import struct
import subprocess
import sys

# (w, h): the shape classes that stress the resize - 1-pixel lines, extreme aspect ratios, odd sides that
# exercise the BMP row padding AND the chunk math (odd n split by nth*4), upscale cases (the min_tokens
# floor blows small sources UP), near-limit wide pictures, and the 4K pair the production sweep cares about.
CORPUS = [
    (1, 1), (1, 4096), (4096, 1), (2000, 3), (3, 2000), (64, 48), (32, 32),
    (1279, 731), (8001, 401), (853, 480), (1920, 1200), (4096, 2160), (2160, 4096),
]


def bmp_bytes(w, h, seed):
    """A deterministic 24-bit BMP: smooth integer gradients plus xorshift grain, so the fixed-point
    kernels see both clipping rails and mid-range taps rather than flat colour."""
    def pixel(x, y):
        r = (x * 263 + y * 71 + seed) & 0xFF
        g = (x * 13 + y * 211 + seed * 57) & 0xFF
        b = ((x ^ y) * 97 + seed * 13) & 0xFF
        if (x + y + seed) & 0x3F == 0:   # salt in hot and cold pixels for the clip8 rails
            r, g, b = 255 - (r >> 1), g >> 7, b & 0xFE
        return r, g, b
    rows = bytearray()
    for y in range(h - 1, -1, -1):       # BMP is bottom-up
        row = bytearray()
        for x in range(w):
            r, g, b = pixel(x, y)
            row += bytes((b, g, r))      # BMP is BGR
        row += b"\0" * ((4 - len(row) & 3) & 3)
        rows += row
    body = len(rows)
    hdr = struct.pack("<2sIHHI", b"BM", 14 + 40 + body, 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, body, 2835, 2835, 0, 0)
    return hdr + dib + rows


def run(selftest, mmproj, env_extra, src, dump):
    env = dict(os.environ, **env_extra)
    if "ROCM_SDK" in env:   # the venv-shipped ROCm SDK keeps libhipblas & friends under <sdk>/lib
        env["LD_LIBRARY_PATH"] = f"{env['ROCM_SDK']}/lib:" + env.get("LD_LIBRARY_PATH", "")
    p = subprocess.run([selftest, "--mmproj", mmproj, "--emit-pixels", dump, src],
                       env=env, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout + p.stderr)
        raise SystemExit(f"selftest failed on {src} at {env_extra} (rc {p.returncode})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", required=True, help="path to build/talus-vision-selftest")
    ap.add_argument("--mmproj", required=True, help="mmproj GGUF that sets the tower geometry")
    ap.add_argument("--threads", default="2,3,7,13,default", help="STRATA_VISION_THREADS values to check against the =1 control")
    ap.add_argument("--work", default="/tmp/opencode/vprep", help="scratch for the corpus and dumps")
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
    a = ap.parse_args()

    vals = [None if t == "default" else int(t) for t in a.threads.split(",")]
    os.makedirs(a.work, exist_ok=True)
    fails = 0
    for w, h in CORPUS:
        src = f"{a.work}/c_{w}x{h}.bmp"
        if not os.path.exists(src):
            with open(src, "wb") as f:
                f.write(bmp_bytes(w, h, w * 65537 + h))
        ctl = f"{a.work}/s_{w}x{h}.1.raw"
        run(a.selftest, a.mmproj, {"STRATA_VISION_THREADS": "1"}, src, ctl)
        for t in vals:
            dup = f"{a.work}/s_{w}x{h}.t.raw"
            run(a.selftest, a.mmproj, {} if t is None else {"STRATA_VISION_THREADS": str(t)}, src, dup)
            same = filecmp.cmp(ctl, dup, shallow=False) and os.path.getsize(ctl) > 0
            tag = "default" if t is None else str(t)
            print(f"{'PASS' if same else 'FAIL'}  {w}x{h}  threads={tag}")
            fails += not same
        os.remove(dup)
    if not a.keep:
        import shutil
        shutil.rmtree(a.work, ignore_errors=True)
    print(f"vision_prep_parity: {len(CORPUS)} shapes x {len(vals)} thread settings, {fails} mismatch(es)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
