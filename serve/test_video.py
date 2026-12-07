"""serve/test_video.py - the legacy server's video input (docs/VIDEO.md): the frame-extraction
module's pure pieces, the intake's video parts, and the prepare() expansion that splices a
video's frames into the prompt as <|video_pad|> runs and hands the engine its temporal grouping.

    python -m unittest serve.test_video -v
"""
from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import video as video_api  # noqa: E402
from serve.frontend import (VIDEO_PARTS, _has_video, _parts_of, _video_source,  # noqa: E402
                            media_of, videos_of)
from serve.server import (IMAGE_PAD, VIDEO_PAD, VISION_START,  # noqa: E402
                          ByteTokenizer, ChatTemplate, MockEngine, Service)

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096


class VideoConfigTests(unittest.TestCase):
    """serve/video.py's config parse: every field has a default; junk falls back."""

    def test_defaults(self):
        c = video_api.video_config({})
        self.assertEqual(c["fps"], 2.0)
        self.assertEqual(c["max_frames"], 64)
        self.assertIsNone(c["max_pixels"])
        self.assertEqual(c["timeout_secs"], 120)
        self.assertEqual(c["ffmpeg_path"], "ffmpeg")
        self.assertEqual(c["ffprobe_path"], "ffprobe")

    def test_overrides(self):
        c = video_api.video_config({"fps": 1.5, "max_frames": 32, "max_pixels": 4096,
                                    "timeout_secs": 30, "ffmpeg_path": "/usr/bin/ffmpeg"})
        self.assertEqual(c["fps"], 1.5)
        self.assertEqual(c["max_frames"], 32)
        self.assertEqual(c["max_pixels"], 4096)
        self.assertEqual(c["timeout_secs"], 30)
        self.assertEqual(c["ffmpeg_path"], "/usr/bin/ffmpeg")

    def test_junk_falls_back(self):
        # a negative fps is junk -> the default; a 0 max_frames clamps to 1; unknown keys ignored
        c = video_api.video_config({"fps": -1, "max_frames": 0, "whatever": True})
        self.assertEqual(c["fps"], 2.0)
        self.assertEqual(c["max_frames"], 1)
        self.assertNotIn("whatever", c)

    def test_non_object_is_defaults(self):
        self.assertEqual(video_api.video_config(None)["fps"], 2.0)
        self.assertEqual(video_api.video_config("7")["max_frames"], 64)


class FrameRateTests(unittest.TestCase):
    def test_rates(self):
        self.assertEqual(video_api.parse_frame_rate("30/1"), 30.0)
        self.assertEqual(video_api.parse_frame_rate("24000/1001"), 24000.0 / 1001.0)
        self.assertEqual(video_api.parse_frame_rate("25"), 25.0)
        self.assertEqual(video_api.parse_frame_rate("0/0"), 0.0)
        self.assertEqual(video_api.parse_frame_rate("junk"), 0.0)
        self.assertEqual(video_api.parse_frame_rate(None), 0.0)


class SamplePlanTests(unittest.TestCase):
    """uniform sampling at fps, bounded by max_frames; unknown duration samples to the ceiling."""

    def test_plan(self):
        self.assertEqual(video_api.sample_plan(10.0, 2.0, 64), 20)     # 10 s at 2 fps -> 20 frames
        self.assertEqual(video_api.sample_plan(100.0, 2.0, 64), 64)    # the ceiling bounds it
        self.assertEqual(video_api.sample_plan(0.1, 2.0, 64), 1)       # a short video still samples one
        self.assertEqual(video_api.sample_plan(0.0, 2.0, 64), 64)      # unknown duration -> ceiling
        self.assertEqual(video_api.sample_plan(10.0, 0.0, 64), 64)     # no rate -> ceiling


class IntakeTests(unittest.TestCase):
    """the request layer reads video parts the same way it reads image parts."""

    def test_has_video(self):
        self.assertTrue(_has_video([{"type": "video_url", "video_url": "u"}]))
        self.assertFalse(_has_video([{"type": "image_url", "image_url": "u"}]))
        self.assertFalse(_has_video("text"))

    def test_video_source_openai(self):
        self.assertEqual(_video_source({"type": "video_url", "video_url": {"url": "http://x/v.mp4"}}),
                         "http://x/v.mp4")
        self.assertEqual(_video_source({"type": "input_video", "video_url": "http://x/v.mp4"}),
                         "http://x/v.mp4")

    def test_video_source_anthropic(self):
        self.assertEqual(_video_source({"type": "video", "source": {"type": "url", "url": "http://x/v.mp4"}}),
                         "http://x/v.mp4")
        self.assertEqual(_video_source({"type": "video", "source": {"type": "base64",
                         "media_type": "video/mp4", "data": "AA=="}}),
                         "data:video/mp4;base64,AA==")

    def test_parts_of_keeps_video_in_order(self):
        content = [{"type": "text", "text": "hi"},
                   {"type": "video_url", "video_url": {"url": "http://x/v.mp4"}}]
        self.assertEqual(_parts_of(content),
                         [{"type": "text", "text": "hi"},
                          {"type": "video", "source": "http://x/v.mp4"}])

    def test_videos_of_and_media_of(self):
        messages = [{"role": "user", "content": [
            {"type": "image", "source": "img"},
            {"type": "video", "source": "vid"},
            {"type": "image", "source": "img2"}]}]
        self.assertEqual(videos_of(messages), ["vid"])
        self.assertEqual(media_of(messages),
                         [("image", "img"), ("video", "vid"), ("image", "img2")])


class FakeVision:
    """the in-engine tower, stood in for: every picture (and video frame) encodes to a fixed
    token count, so the expansion's arithmetic is checkable."""

    native = True
    elastic = False

    def __init__(self, frames):
        self.frames = frames

    def extract_video_frames(self, data, cancel=None):
        return self.frames

    def native_encode(self, s, engine):
        return (b"x" * 10, 4, "64x64")          # (bytes, token count, predicted size)


def make_service(frames):
    tok = ByteTokenizer()
    eng = MockEngine(tok, "ok", max_context=CTX)
    tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
    return Service(eng, tok, tpl, vision=FakeVision(frames))


class PrepareVideoTests(unittest.TestCase):
    """prepare() splices a video's frames into the prompt: the template's one <|video_pad|>
    marker becomes one run of <|video_pad|> tokens per frame, and the engine gets the video's
    temporal grouping (its content hash, its frame count, the <|video_pad|> token id)."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.vpad = self.tok.encode(VIDEO_PAD, parse_special=True)[0]
        self.ipad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]

    def test_video_marker_expands_to_frames(self):
        svc = make_service([b"f1", b"f2", b"f3"])          # 3 frames, 4 tokens each
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "video", "source": "data:video/mp4;base64,dmlk"}]}]
        ids, _, _ = svc.prepare(messages, None, {}, 10)
        # the video's 3 frames x 4 tokens = 12 consecutive <|video_pad|> tokens
        runs = []
        run = 0
        for t in ids:
            if t == self.vpad:
                run += 1
            else:
                if run:
                    runs.append(run)
                run = 0
        if run:
            runs.append(run)
        self.assertEqual(runs, [12])
        # the engine's temporal grouping rides the request
        self.assertEqual(svc.embeddings.vid_frames, 3)
        self.assertEqual(svc.embeddings.vid_pad, self.vpad)
        self.assertEqual(len(svc.embeddings.vid_keys), 64)         # a whole-video SHA-256 hex

    def test_video_plus_images_interleave(self):
        svc = make_service([b"f1", b"f2"])                          # 2 frames
        messages = [{"role": "user", "content": [
            {"type": "image", "source": "data:image/png;base64,AA=="},
            {"type": "video", "source": "data:video/mp4;base64,dmlk"},
            {"type": "image", "source": "data:image/png;base64,AA=="}]}]
        ids, _, _ = svc.prepare(messages, None, {}, 10)
        vruns, iruns = [], []
        vrun = irun = 0
        for t in ids:
            if t == self.vpad:
                vrun += 1
                if irun:
                    iruns.append(irun)
                irun = 0
            elif t == self.ipad:
                irun += 1
                if vrun:
                    vruns.append(vrun)
                vrun = 0
            else:
                if vrun:
                    vruns.append(vrun)
                if irun:
                    iruns.append(irun)
                vrun = irun = 0
        if vrun:
            vruns.append(vrun)
        if irun:
            iruns.append(irun)
        self.assertEqual(vruns, [8])                               # 2 frames x 4 tokens
        self.assertEqual(iruns, [4, 4])                            # one image each, 4 tokens
        self.assertEqual(svc.embeddings.vid_frames, 2)

    def test_at_most_one_video_per_request(self):
        svc = make_service([b"f1"])
        messages = [{"role": "user", "content": [
            {"type": "video", "source": "data:video/mp4;base64,dmlk"},
            {"type": "video", "source": "data:video/mp4;base64,dmlk"}]}]
        try:
            svc.prepare(messages, None, {}, 10)
            self.fail("two videos in one request should be refused")
        except ValueError as e:
            self.assertIn("at most one video", str(e))


if __name__ == "__main__":
    unittest.main()