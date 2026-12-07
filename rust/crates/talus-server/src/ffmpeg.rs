//! ffmpeg frame extraction for video input (docs/VIDEO.md, V1).
//!
//! Video input reuses the image stack end to end: the server extracts the video's
//! frames here, and each frame rides the engine's `@raw` path exactly like a picture
//! does.  This module is the only piece that is new; everything behind the frame
//! bytes is the existing image machinery.
//!
//! The pipeline: materialise the source to a temp file (ffmpeg needs a seekable file
//! for uniform sampling; a URL goes through `curl` the same way image fetches do),
//! probe it with `ffprobe` (duration + frame rate + dimensions), plan the sampling
//! (uniform at `fps`, capped by `max_frames`), run `ffmpeg` once with the `fps`
//! filter writing numbered JPEGs, and read them back in name order.

use crate::json::JsonValue;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

// ---------------------------------------------------------------- VideoConfig

/// The run config's `"video"` block (under `"vision"`): how a video is probed and
/// sampled.  Every field has a default; the block is optional, and its presence is
/// what enables video intake at all.
#[derive(Clone, Debug)]
pub struct VideoConfig {
    /// the ffmpeg binary (PATH by default, as `curl` is for fetches)
    pub ffmpeg_path: PathBuf,
    /// the ffprobe binary (PATH by default)
    pub ffprobe_path: PathBuf,
    /// the frame-sampling rate: uniform sampling at this rate per second of video
    pub fps: f64,
    /// the frame-count ceiling per video (the engine's row budget is the hard cap
    /// downstream; this bounds the extraction itself)
    pub max_frames: usize,
    /// a per-frame pixel ceiling for the frame's own `smart_resize` prediction
    /// (0/None = the tower's bound)
    pub max_pixels: Option<usize>,
    /// how long one ffmpeg/ffprobe run may take before the extraction is refused
    pub timeout_secs: u64,
    /// uniform sampling opt-in (docs/VIDEO.md V1): the default takes the
    /// video's first `max_frames / fps` seconds (the `fps=` filter + `-frames:v`
    /// cap is a prefix); with this on, the filter rate drops to
    /// `count / duration` so the frames spread across the whole clip.
    pub uniform: bool,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            ffmpeg_path: PathBuf::from("ffmpeg"),
            ffprobe_path: PathBuf::from("ffprobe"),
            fps: 2.0,
            max_frames: 64,
            max_pixels: None,
            timeout_secs: 120,
            uniform: false,
        }
    }
}

impl VideoConfig {
    /// Parse the `"video"` block.  Unknown keys are ignored (the run config's
    /// culture: extra keys never refuse a request).
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let mut c = Self::default();
        if v.as_object().is_none() {
            return Err("video: the \"video\" config key must be an object".to_string());
        }
        if let Some(s) = v.get_str("ffmpeg_path").filter(|s| !s.trim().is_empty()) {
            c.ffmpeg_path = PathBuf::from(s);
        }
        if let Some(s) = v.get_str("ffprobe_path").filter(|s| !s.trim().is_empty()) {
            c.ffprobe_path = PathBuf::from(s);
        }
        if let Some(n) = v.get("fps").and_then(|x| x.as_f64()) {
            if n > 0.0 {
                c.fps = n;
            }
        }
        if let Some(n) = v.get("max_frames").and_then(|x| x.as_i64()) {
            c.max_frames = n.max(1) as usize;
        }
        if let Some(n) = v.get("max_pixels").and_then(|x| x.as_i64()) {
            c.max_pixels = Some(n.max(1) as usize);
        }
        if let Some(n) = v.get("timeout_secs").and_then(|x| x.as_i64()) {
            c.timeout_secs = n.max(1) as u64;
        }
        c.uniform = v.get_bool("uniform") == Some(true);
        Ok(c)
    }
}

// ---------------------------------------------------------------- probe

/// What `ffprobe` reports about one video: the stream's dimensions and frame rate,
/// and the container's duration.
#[derive(Clone, Debug)]
pub struct VideoProbe {
    pub width: i64,
    pub height: i64,
    pub duration_secs: f64,
    /// the stream's frame rate; `0.0` when the file reports none
    pub fps: f64,
}

/// `n/d` frame rates ("30/1", "24000/1001"); a bare number is taken as-is.
fn parse_frame_rate(rate: &str) -> f64 {
    match rate.split_once('/') {
        Some((num, den)) => {
            let n = num.trim().parse::<f64>().unwrap_or(0.0);
            let d = den.trim().parse::<f64>().unwrap_or(0.0);
            if d > 0.0 {
                n / d
            } else {
                0.0
            }
        }
        None => rate.trim().parse::<f64>().unwrap_or(0.0),
    }
}

/// Probe one video file.  `Err` is the client's 400 text (an unreadable file, or a
/// file with no video stream).
pub fn probe_video(path: &Path, cfg: &VideoConfig) -> Result<VideoProbe, String> {
    let out = Command::new(&cfg.ffprobe_path)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("video: probing needs ffprobe on PATH ({e})"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!(
            "video: ffprobe failed ({}: {})",
            out.status.code().unwrap_or(-1),
            if err.is_empty() {
                "no error text"
            } else {
                &err
            }
        ));
    }
    let raw = JsonValue::parse(&String::from_utf8_lossy(&out.stdout))
        .map_err(|_| "video: ffprobe returned no JSON".to_string())?;
    let streams = raw
        .get("streams")
        .and_then(|s| s.as_array())
        .ok_or_else(|| "video: the file has no streams".to_string())?;
    if streams.is_empty() {
        return Err("video: the file has no video stream".to_string());
    }
    let st = &streams[0];
    let mut fps = 0.0;
    if let Some(rate) = st.get_str("r_frame_rate") {
        fps = parse_frame_rate(rate);
    }
    if fps <= 0.0 {
        if let Some(rate) = st.get_str("avg_frame_rate") {
            fps = parse_frame_rate(rate);
        }
    }
    let duration = raw
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|d| d.as_f64())
        .unwrap_or(0.0);
    Ok(VideoProbe {
        width: st.get_i64("width").unwrap_or(0),
        height: st.get_i64("height").unwrap_or(0),
        duration_secs: duration,
        fps,
    })
}

// ---------------------------------------------------------------- sampling plan

/// The frame count a video samples at: uniform sampling at `fps`, bounded by
/// `max_frames`.  A video of unknown duration (`0`) samples up to the ceiling; the
/// `-frames:v` cap bounds it either way.
pub fn sample_plan(duration_secs: f64, fps: f64, max_frames: usize) -> usize {
    if fps <= 0.0 || duration_secs <= 0.0 {
        return max_frames;
    }
    let want = (duration_secs * fps).ceil() as usize;
    want.max(1).min(max_frames)
}

/// The frame-sampling rate the `fps=` filter actually runs at.  Uniform
/// opt-in spreads the `count` frames across the whole clip (`count /
/// duration`); the default keeps `cfg_fps` — the `fps=` filter + `-frames:v`
/// cap is then a prefix of the clip.  A video of unknown duration (`0`) has
/// no uniform rate to compute, so it keeps `cfg_fps` either way.
pub fn effective_fps(uniform: bool, cfg_fps: f64, duration_secs: f64, count: usize) -> f64 {
    if uniform && duration_secs > 0.0 {
        (count as f64) / duration_secs
    } else {
        cfg_fps
    }
}

// ---------------------------------------------------------------- extraction

/// The numbered JPEG pattern ffmpeg writes (`%04d` keeps the name order the
/// read-back sorts by).
const JPEG_PATTERN: &str = "%04d.jpg";

/// A video's frames, in sampling order: each one an encoded-image byte string
/// (JPEG) that rides the engine's `@raw` path exactly like a picture does.
/// `Err` is the client's 400 text.
pub fn extract_frames_bytes(bytes: &[u8], cfg: &VideoConfig) -> Result<Vec<Vec<u8>>, String> {
    // the temp dir is named for the content and two concurrent extractions never
    // share one.  It lands on tmpfs (`/dev/shm`, RAM) when that mount is present, so
    // the extraction never touches disk: the video bytes are already in RAM (fetched
    // above), and writing them back to a disk-backed `/tmp` would be pure waste — the
    // frames are read back into RAM either way.  (docs/VIDEO.md, zero-disk note.)  The
    // temp *file* itself is still required — ffmpeg's demuxer must seek (a non-faststart
    // MP4's `moov` sits after `mdat`, and a stdin pipe is not seekable), but it is
    // RAM-backed, not disk-backed.  Falls back to the system temp dir where there is no
    // tmpfs mount.
    let dir_name = format!(
        "talus-video-{}-{}",
        std::process::id(),
        crate::vision::picture_key(bytes)
    );
    let dir = if PathBuf::from("/dev/shm").exists() {
        PathBuf::from("/dev/shm").join(dir_name)
    } else {
        std::env::temp_dir().join(dir_name)
    };
    let frames_dir = dir.join("frames");
    std::fs::create_dir_all(&frames_dir).map_err(|e| {
        format!(
            "video: cannot create the extraction dir {}: {e}",
            dir.display()
        )
    })?;
    let file = dir.join("video");
    std::fs::write(&file, bytes)
        .map_err(|e| format!("video: cannot write the video file {}: {e}", file.display()))?;

    let probe = probe_video(&file, cfg)?;
    let count = sample_plan(probe.duration_secs, cfg.fps, cfg.max_frames);
    // uniform sampling opt-in (docs/VIDEO.md V1): `effective_fps` spreads the
    // `count` frames across the whole clip when `uniform` is on; the default
    // keeps `cfg.fps` (the prefix).
    let eff_fps = effective_fps(cfg.uniform, cfg.fps, probe.duration_secs, count);
    let pattern = format!("{}/{}", frames_dir.display(), JPEG_PATTERN);
    let out = Command::new(&cfg.ffmpeg_path)
        .args(["-v", "error", "-i"])
        .arg(&file)
        .args(["-vf"])
        .arg(format!("fps={:.3}", eff_fps))
        .args(["-frames:v"])
        .arg(count.to_string())
        .args(["-q:v", "3"])
        .arg(pattern)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("video: extraction needs ffmpeg on PATH ({e})"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!(
            "video: ffmpeg failed ({}: {})",
            out.status.code().unwrap_or(-1),
            if err.is_empty() {
                "no error text"
            } else {
                &err
            }
        ));
    }

    // read the frames back in name order (the zero-padded names sort numerically)
    let mut frames: Vec<(String, PathBuf)> = std::fs::read_dir(&frames_dir)
        .map_err(|e| format!("video: cannot read the frames dir: {e}"))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            Some((name, e.path()))
        })
        .collect();
    frames.sort();
    let mut out_frames: Vec<Vec<u8>> = Vec::with_capacity(frames.len());
    for (_, path) in frames {
        let b = std::fs::read(&path)
            .map_err(|e| format!("video: cannot read frame {}: {e}", path.display()))?;
        out_frames.push(b);
    }
    let _ = std::fs::remove_dir_all(&dir);
    if out_frames.is_empty() {
        return Err(
            "video: ffmpeg extracted no frames (not a video, or an unreadable one?)".to_string(),
        );
    }
    Ok(out_frames)
}

/// Fetch a video's bytes (the image fetch's own source rules — data: URL,
/// `file://`, `http(s)://` via curl, or a plain path) and extract its frames.
pub fn extract_frames(source: &str, cfg: &VideoConfig) -> Result<Vec<Vec<u8>>, String> {
    let bytes = crate::vision::fetch_bytes(source, cfg.timeout_secs)?;
    extract_frames_bytes(&bytes, cfg)
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_config_parses_and_defaults() {
        let ok =
            JsonValue::parse(r#"{"fps":1.5,"max_frames":32,"max_pixels":4096,"timeout_secs":30}"#)
                .unwrap();
        let c = VideoConfig::from_json(&ok).unwrap();
        assert_eq!(c.fps, 1.5);
        assert_eq!(c.max_frames, 32);
        assert_eq!(c.max_pixels, Some(4096));
        assert_eq!(c.timeout_secs, 30);
        // the defaults: PATH binaries, 2 fps, 64 frames
        let empty = JsonValue::parse(r#"{}"#).unwrap();
        let d = VideoConfig::from_json(&empty).unwrap();
        assert_eq!(d.fps, 2.0);
        assert_eq!(d.max_frames, 64);
        assert!(d.max_pixels.is_none());
        // a non-object refuses
        let scalar = JsonValue::parse("7").unwrap();
        assert!(VideoConfig::from_json(&scalar).is_err());
        // unknown keys are ignored, junk values fall back
        let junk = JsonValue::parse(r#"{"fps":-1,"max_frames":0,"whatever":true}"#).unwrap();
        let j = VideoConfig::from_json(&junk).unwrap();
        assert_eq!(j.fps, 2.0);
        assert_eq!(j.max_frames, 1);
    }

    #[test]
    fn frame_rates_parse() {
        assert_eq!(parse_frame_rate("30/1"), 30.0);
        assert_eq!(parse_frame_rate("24000/1001"), 24000.0 / 1001.0);
        assert_eq!(parse_frame_rate("25"), 25.0);
        assert_eq!(parse_frame_rate("0/0"), 0.0);
        assert_eq!(parse_frame_rate("junk"), 0.0);
    }

    #[test]
    fn sample_plan_is_uniform_and_capped() {
        // 10 s at 2 fps -> 20 frames
        assert_eq!(sample_plan(10.0, 2.0, 64), 20);
        // the ceiling bounds it
        assert_eq!(sample_plan(100.0, 2.0, 64), 64);
        // a short video still samples at least one frame
        assert_eq!(sample_plan(0.1, 2.0, 64), 1);
        // an unknown duration samples up to the ceiling
        assert_eq!(sample_plan(0.0, 2.0, 64), 64);
    }

    #[test]
    fn uniform_sampling_is_opt_in() {
        // the default keeps the prefix behavior
        let empty = JsonValue::parse(r#"{}"#).unwrap();
        let d = VideoConfig::from_json(&empty).unwrap();
        assert!(!d.uniform);
        // opt-in parses
        let on = JsonValue::parse(r#"{"uniform":true}"#).unwrap();
        let c = VideoConfig::from_json(&on).unwrap();
        assert!(c.uniform);
    }

    #[test]
    fn effective_fps_prefix_is_the_default_and_uniform_spreads() {
        // the default keeps `cfg.fps` (the prefix): a 60 s clip at 2 fps with a
        // 64-frame ceiling runs the filter at 2 fps, so it takes the first 32 s.
        assert_eq!(effective_fps(false, 2.0, 60.0, 64), 2.0);
        // uniform opt-in drops the rate to `count / duration` so the 64 frames
        // spread across the whole 60 s clip (~1.07 fps).
        assert_eq!(effective_fps(true, 2.0, 60.0, 64), 64.0 / 60.0);
        // a clip shorter than the ceiling is unaffected either way
        assert_eq!(effective_fps(true, 2.0, 10.0, 20), 2.0);
        // an unknown duration has no uniform rate to compute
        assert_eq!(effective_fps(true, 2.0, 0.0, 64), 2.0);
    }
}
