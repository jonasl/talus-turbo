"""serve/video.py - ffmpeg frame extraction for video input (docs/VIDEO.md, V1).

Video input reuses the image stack end to end: the server extracts the video's
frames here, and each frame rides the engine's `@raw` path exactly like a
picture does.  This module is the only piece that is new; everything behind
the frame bytes is the existing image machinery.

The pipeline: materialise the source to a temp file (ffmpeg needs a seekable
file for uniform sampling), probe it with `ffprobe` (duration + frame rate),
plan the sampling (uniform at `fps`, capped by `max_frames`), run `ffmpeg`
once with the `fps` filter writing numbered JPEGs, and read them back in name
order.  It is the legacy server's mirror of
rust/crates/talus-server/src/ffmpeg.rs - the same semantics, the same
defaults.
"""
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


VIDEO_DEFAULTS = {"ffmpeg_path": "ffmpeg",          # PATH by default, as `curl` is for fetches
                  "ffprobe_path": "ffprobe",        # PATH by default
                  "fps": 2.0,                       # uniform sampling at this rate per second of video
                  "max_frames": 64,                 # the frame-count ceiling per video
                  "max_pixels": None,               # 0/None = the tower's bound
                  "timeout_secs": 120}              # one ffmpeg/ffprobe run's deadline


def video_config(v):
    """The run config's "video" block (under "vision"): how a video is probed and sampled.
    Every field has a default; junk values fall back (the run config's culture: a bad value
    never refuses a request)."""
    c = dict(VIDEO_DEFAULTS)
    if not isinstance(v, dict):
        return c
    for k in ("ffmpeg_path", "ffprobe_path"):
        s = v.get(k)
        if isinstance(s, str) and s.strip():
            c[k] = s.strip()
    fps = v.get("fps")
    if isinstance(fps, (int, float)) and not isinstance(fps, bool) and float(fps) > 0.0:
        c["fps"] = float(fps)
    for k in ("max_frames", "timeout_secs"):
        n = v.get(k)
        if isinstance(n, int) and not isinstance(n, bool) and n >= 0:
            c[k] = max(1, n)
    n = v.get("max_pixels")
    if isinstance(n, int) and not isinstance(n, bool) and n >= 0:
        c["max_pixels"] = max(1, n)
    return c


def parse_frame_rate(rate):
    """`n/d` frame rates ("30/1", "24000/1001"); a bare number is taken as-is.  Junk is 0."""
    if not isinstance(rate, str):
        return 0.0
    if "/" in rate:
        num, _, den = rate.partition("/")
        try:
            n = float(num.strip())
            d = float(den.strip())
        except ValueError:
            return 0.0
        return n / d if d > 0.0 else 0.0
    try:
        return float(rate.strip())
    except ValueError:
        return 0.0


def probe_video(path, vcfg):
    """What `ffprobe` reports about one video file: the container's duration and the stream's
    frame rate.  `ValueError` is the client's 400 text (an unreadable file, or a file with no
    video stream)."""
    cmd = [vcfg["ffprobe_path"], "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
           "-show_entries", "format=duration", "-of", "json", str(path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=vcfg["timeout_secs"])
    except subprocess.TimeoutExpired:
        raise ValueError(f"video: ffprobe did not finish in {vcfg['timeout_secs']} s")
    except (OSError, subprocess.SubprocessError) as e:
        raise ValueError(f"video: probing needs ffprobe ({e})")
    if r.returncode != 0:
        err = (r.stderr or "").strip() or "no error text"
        raise ValueError(f"video: ffprobe failed ({r.returncode}: {err})")
    try:
        raw = json.loads(r.stdout)
    except ValueError:
        raise ValueError("video: ffprobe returned no JSON")
    streams = raw.get("streams") if isinstance(raw, dict) else None
    if not isinstance(streams, list) or not streams:
        raise ValueError("video: the file has no video stream")
    st = streams[0] if isinstance(streams[0], dict) else {}
    fps = parse_frame_rate(st.get("r_frame_rate"))
    if fps <= 0.0:
        fps = parse_frame_rate(st.get("avg_frame_rate"))
    duration = 0.0
    fmt = raw.get("format")
    if isinstance(fmt, dict):
        try:
            duration = float(fmt.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
    return duration, fps


def sample_plan(duration_secs, fps, max_frames):
    """The frame count a video samples at: uniform sampling at `fps`, bounded by `max_frames`.
    A video of unknown duration (0) samples up to the ceiling; the `-frames:v` cap bounds it
    either way."""
    if fps <= 0.0 or duration_secs <= 0.0:
        return max_frames
    want = int(math.ceil(duration_secs * fps))
    return max(1, min(want, max_frames))


JPEG_PATTERN = "%04d.jpg"    # the zero-padded names sort numerically


def extract_frames_bytes(data, vcfg):
    """A video's frames, in sampling order: each one an encoded-image byte string (JPEG) that
    rides the image path exactly like a picture does.  `ValueError` is the client's 400 text."""
    # Land the work dir on tmpfs (`/dev/shm`, RAM) when that mount is present, so the
    # extraction never touches disk: the bytes are already in RAM, and writing them back
    # to a disk-backed `/tmp` is pure waste (docs/VIDEO.md, zero-disk note).  The temp
    # *file* is still required — ffmpeg's demuxer must seek (a non-faststart MP4's `moov`
    # sits after `mdat`, and a stdin pipe is not seekable) — but it is RAM-backed, not
    # disk-backed.  `dir=None` falls back to the system temp dir where there is no tmpfs.
    base = "/dev/shm" if Path("/dev/shm").exists() else None
    work = Path(tempfile.mkdtemp(prefix="talus-video-", dir=base))
    try:
        file = work / "video"
        try:
            file.write_bytes(data)
        except OSError as e:
            raise ValueError(f"video: cannot write the video file ({e})")
        duration, fps = probe_video(file, vcfg)
        count = sample_plan(duration, vcfg["fps"], vcfg["max_frames"])
        frames_dir = work / "frames"
        try:
            frames_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ValueError(f"video: cannot create the extraction dir ({e})")
        cmd = [vcfg["ffmpeg_path"], "-v", "error", "-i", str(file),
               "-vf", f"fps={vcfg['fps']:.3f}", "-frames:v", str(count),
               "-q:v", "3", str(frames_dir / JPEG_PATTERN)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=vcfg["timeout_secs"])
        except subprocess.TimeoutExpired:
            raise ValueError(f"video: ffmpeg did not finish in {vcfg['timeout_secs']} s")
        except (OSError, subprocess.SubprocessError) as e:
            raise ValueError(f"video: extraction needs ffmpeg ({e})")
        if r.returncode != 0:
            err = (r.stderr or "").strip() or "no error text"
            raise ValueError(f"video: ffmpeg failed ({r.returncode}: {err})")
        frames = []
        for name in sorted(os.listdir(str(frames_dir))):
            if name.endswith(".jpg"):
                try:
                    frames.append((frames_dir / name).read_bytes())
                except OSError as e:
                    raise ValueError(f"video: cannot read frame {name} ({e})")
        if not frames:
            raise ValueError("video: ffmpeg extracted no frames (not a video, or an unreadable one?)")
        return frames
    finally:
        shutil.rmtree(str(work), ignore_errors=True)