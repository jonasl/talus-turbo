//! Option-B vision glue: drives Strata's `strata-vision` image encoder as a subprocess and hands
//! the embeddings to the engine as GENI's SVE1 file, mirroring `Vision` in Strata's `serve/server.py`.
//!
//! Encoder protocol (verified against `tools/vision/own/own_reader.cpp`):
//!   encoder -> `READY <out_dim> own` once the mmproj is loaded
//!   us      -> `ENC <image-file> <out-file>` (the last space splits the two paths, so the out
//!             path may not hold one; ours are hex names)
//!   encoder -> `OK <n> <nx> <ny> <ms>` and wrote an SVE1 record to `<out-file>`, or `ERR <reason>`
//!   us      -> `QUIT` to stop
//! An `ERR` line leaves the encoder alive (it is one picture's refusal). A vanished line stream
//! means the process died: the picture is retried once against a fresh spawn.
//!
//! Caching is the server's job, not the encoder's (`own_reader` re-encodes every `ENC`): each
//! picture's embeddings are content-addressed as `<dir>/<key>.sve`, where `key` is the first 8
//! bytes of the picture bytes' SHA-256 in hex. That hex is also the GENI `img_keys=` value
//! (#2228), so the engine's conversation cache names the picture the same way. A request's
//! images are concatenated into one combine file named for the SHA-256 of the concatenation:
//! keyed on content, never on size, so two different pictures of equal bytes never share a
//! file (the same-size collision that voided PR #7's vision eval).

use crate::json::JsonValue;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::Mutex;
use std::time::Duration;

// ---------------------------------------------------------------- sha256 (hand-rolled: the crate keeps its no-dependency rule)

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
const SHA_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// SHA-256 over `data`. Verified against `sha2(1)` output vectors in the tests below.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = SHA_H0;
    let bits = (data.len() as u64) * 8;
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for j in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA_K[j])
                .wrapping_add(w[j]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let mj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(mj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(v);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha256_hex(data: &[u8]) -> String {
    sha256(data).iter().map(|b| format!("{b:02x}")).collect()
}

/// The picture's cache key and GENI `img_keys=` value (#2228): SHA-256's first 8 bytes in hex.
/// The engine parses these hex values as u64 keys, so exactly 16 hex digits, no more.
pub fn picture_key(bytes: &[u8]) -> String {
    let h = sha256(bytes);
    h[..8].iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------- base64 (standard and URL-safe alphabets, padding optional)

/// Decode base64 with either alphabet; `None` on malformed input. Tolerates the absent padding
/// data-URL payloads sometimes carry, and embedded newlines (some clients wrap at 76 columns).
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u64> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u64),
            b'a'..=b'z' => Some((c - b'a' + 26) as u64),
            b'0'..=b'9' => Some((c - b'0' + 52) as u64),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let mut acc: u64 = 0;
    let mut bits = 0u32;
    let mut out = Vec::with_capacity(s.len() * 3 / 4 + 1);
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        i += 1;
        if c == b'=' {
            // padding: only ever at the end, and nothing after it but the other '='
            if bytes[i..]
                .iter()
                .any(|&b| b != b'=' && b != b'\r' && b != b'\n')
            {
                return None;
            }
            break;
        }
        if c == b'\r' || c == b'\n' || c == b' ' {
            continue;
        }
        let v = val(c)?;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    if bits >= 6 {
        return None; // a full byte minus one 6-bit group: a leftover sextet is malformed
    }
    Some(out)
}

/// A data URL's payload (`data:image/png;base64,<b64>`); `None` when it is not one. A URL-safe
/// payload decodes the same way (`val()` accepts both alphabets).
pub fn decode_data_url(url: &str) -> Option<Vec<u8>> {
    let rest = url.get(5..).filter(|_| url.starts_with("data:"))?;
    let (_, b64) = rest.split_once(',')?;
    base64_decode(b64)
}

/// Fetch an image's bytes from `http(s)://`, `file://`, a plain path, or a data URL.
/// HTTP goes through `curl` (the crate has no HTTP client and keeps it that way, as `server.py` did).
pub fn fetch_bytes(source: &str, timeout_secs: u64) -> Result<Vec<u8>, String> {
    if let Some(b) = decode_data_url(source) {
        return Ok(b);
    }
    if let Some(p) = source.strip_prefix("file://") {
        return std::fs::read(p).map_err(|e| format!("vision: cannot read {p}: {e}"));
    }
    let is_url = source.starts_with("http://") || source.starts_with("https://");
    if !is_url {
        return std::fs::read(source).map_err(|e| format!("vision: cannot read {source}: {e}"));
    }
    let out = Command::new("curl")
        .args(["-sS", "-L", "--max-time"])
        .arg(timeout_secs.to_string())
        .arg(source)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("vision: fetching {source} needs curl on PATH ({e})"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!(
            "vision: curl failed for {source} ({}: {})",
            out.status.code().unwrap_or(-1),
            if err.is_empty() {
                "no error text"
            } else {
                &err
            }
        ));
    }
    if out.stdout.is_empty() {
        return Err(format!("vision: {source} returned no bytes"));
    }
    Ok(out.stdout)
}

// ---------------------------------------------------------------- format sniffing (the encoder's image reader is stb: no WebP)

/// The formats `image_load_file` (stb) actually reads, by magic. `Err` carries the refusal's text:
/// WebP gets its own, since clients send it often and "unsupported image format" would not say why.
pub fn sniff(bytes: &[u8]) -> Result<&'static str, String> {
    let head = [0u8; 12];
    let h = if bytes.len() >= 12 {
        let mut b = head;
        b.copy_from_slice(&bytes[..12]);
        b
    } else {
        let mut b = head;
        b[..bytes.len()].copy_from_slice(bytes);
        b
    };
    if h[..3] == [0xff, 0xd8, 0xff] {
        return Ok("jpeg");
    }
    if h[..4] == [0x89, b'P', b'N', b'G'] {
        return Ok("png");
    }
    if h[..2] == *b"BM" {
        return Ok("bmp");
    }
    if h[..4] == *b"GIF8" {
        return Ok("gif");
    }
    if h[..4] == *b"RIFF" && h[8..12] == *b"WEBP" {
        return Err("vision: WebP is not readable by the image encoder \
                    (it handles JPEG, PNG, BMP and GIF): convert the picture first"
            .to_string());
    }
    Err(format!(
        "vision: unrecognised image format (first bytes {:02x}{:02x}): the encoder reads JPEG, PNG, BMP and GIF",
        h[0], h[1]
    ))
}

// ---------------------------------------------------------------- run-config block

/// The run config's `"vision"` block: the encoder subprocess and its cache.
#[derive(Clone, Debug)]
pub struct VisionConfig {
    /// the `strata-vision` (or `strata-vision-hip`) binary; unused (and omissible) with `native`
    pub exe: PathBuf,
    /// the model's mmproj file: vision tower + projector, its `out_dim` must equal the model's `n_embd`
    pub mmproj: PathBuf,
    /// "native": true - the vision tower runs inside the engine (the `tk_vision_*` group in
    /// libtalus_kernels.so), fed as the GENI `@raw` form: no encoder subprocess, no embeddings
    /// files.  The config's mmproj names the tower's weights for the engine (its environment),
    /// and pictures travel with each request's line instead.
    pub native: bool,
    /// Which model family's vision contract the native tower speaks: `""`/absent = qwen/Strata
    /// (`<|vision_start|><|image_pad|>` markers, `smart_resize` prediction), `"nemochonk"` =
    /// Mistral 5 Pixtral (`[IMG]` × n_rows + `[IMG_END]`, longest-edge align=28), `"gemma4"` =
    /// gemma-4 (the chat template writes one `<|image|>` per picture; the splice expands
    /// start/soft/end around it and predicts rows with gemma-4's aspect-preserving resize).
    pub family: String,
    /// accepted by the CLI and ignored (our tower never tokenizes the text model) — kept so
    /// `server.py` run configs transfer unchanged
    pub model: Option<PathBuf>,
    /// GPU encode (`--gpu`); default false, matching `server.py`, so the encoder never contends
    /// with the engine's GPU work
    pub gpu: bool,
    pub threads: Option<usize>,
    pub max_image_tokens: Option<usize>,
    pub min_image_tokens: Option<usize>,
    /// native mode only: the engine's per-request image-row cap (`TALUS_VISION_MAX_ROWS`, engine
    /// default 16384).  The cap counts every picture's rows in one request - row-cache hits
    /// included, since a cached picture still spends its rows in the prompt.  Unset = the engine
    /// keeps its own default; an explicit `"env"` entry of the variable wins over this key.
    pub max_rows: Option<usize>,
    /// how long one `ENC` may take before the encoder is declared dead mid-picture
    pub enc_timeout_secs: u64,
    /// how long `READY` may take after a spawn (mmproj load + GPU warm-up)
    pub ready_timeout_secs: u64,
    /// `LD_LIBRARY_PATH` entries for the encoder child (its HIP runtime may live outside the
    /// default search path, as for the engine's `lib_dirs`)
    pub lib_dirs: Vec<String>,
    /// where the `.img`/`.sve` files live; default `<temp>/talus-vision-<pid>`
    pub cache_dir: Option<PathBuf>,
    /// cached pictures before the least-recently-used one is dropped (and its `.sve` deleted)
    pub cache_entries: usize,
    /// Optional byte budget (MiB) for the in-RAM video frame cache (`0` = count cap only).
    pub video_cache_mib: usize,
    /// the `"video"` sub-object: video input support (docs/VIDEO.md).  `None` =
    /// video parts are refused.  Video works in native mode only: the server
    /// extracts the video's frames with ffmpeg and each frame rides the `@raw`
    /// path exactly like a picture does.
    pub video: Option<crate::ffmpeg::VideoConfig>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            exe: PathBuf::new(),
            mmproj: PathBuf::new(),
            native: false,
            family: String::new(),
            model: None,
            gpu: false,
            threads: None,
            max_image_tokens: None,
            min_image_tokens: None,
            max_rows: None,
            enc_timeout_secs: 120,
            ready_timeout_secs: 300,
            lib_dirs: Vec::new(),
            cache_dir: None,
            cache_entries: 64,
            video_cache_mib: 0,
            video: None,
        }
    }
}

impl VisionConfig {
    /// Parse the `"vision"` block. `exe` and `mmproj` are required non-empty strings; paths are
    /// taken as written (the engine's args are, so the run config's culture is absolute paths).
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let mut c = Self::default();
        if v.as_object().is_none() {
            return Err("vision: the \"vision\" config key must be an object".to_string());
        }
        let req = |k: &str| -> Result<PathBuf, String> {
            v.get_str(k)
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .ok_or_else(|| {
                    format!("vision: \"{k}\" is required (path to the encoder binary / mmproj)")
                })
        };
        c.exe = if v.get_bool("native") == Some(true) {
            v.get_str("exe")
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_default()
        } else {
            req("exe")?
        };
        c.mmproj = req("mmproj")?;
        c.native = v.get_bool("native") == Some(true);
        c.family = v
            .get_str("family")
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        c.model = v
            .get_str("model")
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        if let Some(g) = v.get_bool("gpu") {
            c.gpu = g;
        }
        if let Some(n) = v.get("max_tokens").and_then(|x| x.as_i64()) {
            c.max_image_tokens = Some(n.max(1) as usize);
        }
        if let Some(n) = v.get("min_tokens").and_then(|x| x.as_i64()) {
            c.min_image_tokens = Some(n.max(1) as usize);
        }
        if let Some(x) = v.get("max_rows") {
            let n = x.as_i64().filter(|n| *n > 0).ok_or_else(|| {
                "vision: \"max_rows\" must be a positive integer (the engine's per-request image-row cap)".to_string()
            })?;
            c.max_rows = Some(n as usize);
        }
        if let Some(n) = v.get("threads").and_then(|x| x.as_i64()) {
            c.threads = Some(n.max(1) as usize);
        }
        if let Some(n) = v.get("enc_timeout_secs").and_then(|x| x.as_i64()) {
            c.enc_timeout_secs = n.max(1) as u64;
        }
        if let Some(n) = v.get("ready_timeout_secs").and_then(|x| x.as_i64()) {
            c.ready_timeout_secs = n.max(1) as u64;
        }
        if let Some(dir) = v.get_str("cache_dir").filter(|s| !s.trim().is_empty()) {
            c.cache_dir = Some(PathBuf::from(dir));
        }
        if let Some(n) = v.get("cache_entries").and_then(|x| x.as_i64()) {
            c.cache_entries = n.max(1) as usize;
        }
        if let Some(n) = v.get("video_cache_mib").and_then(|x| x.as_i64()) {
            c.video_cache_mib = n.max(0) as usize;
        }
        if let Some(arr) = v.get("lib_dirs").and_then(|x| x.as_array()) {
            c.lib_dirs = arr
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect();
        }
        if let Some(vo) = v.get("video") {
            if vo.is_object() {
                c.video = Some(crate::ffmpeg::VideoConfig::from_json(vo)?);
            }
        }
        Ok(c)
    }
}

// ---------------------------------------------------------------- native tower geometry

/// The tower's target size for a `width x height` picture (HF's smart_resize, as mtmd and
/// src/vision/image_prep.cpp do it): sides rounded to `align`, then bounded by the pixel limits
/// (0 = no bound).  A native-mode server counts image tokens before the request goes out, and the
/// engine checks the answer against what its tower actually prepared.  The arithmetic is f32
/// throughout, term for term like image_prep.cpp: rounding is exactly where a double-precision
/// port would disagree.
pub fn smart_resize(
    width: i64,
    height: i64,
    align: i64,
    min_pixels: i64,
    max_pixels: i64,
) -> (i64, i64) {
    let round_by_factor = |x: f32| ((x / align as f32).round()) as i64 * align;
    let ceil_by_factor = |x: f32| (x / align as f32).ceil() as i64 * align;
    let floor_by_factor = |x: f32| (x / align as f32).floor() as i64 * align;
    if width <= 0 || height <= 0 || align <= 0 {
        return (0, 0);
    }
    let (w, h) = (width as i32, height as i32); // image_prep.cpp computes in C int; same width here
    let mut w_bar = align.max(round_by_factor(w as f32));
    let mut h_bar = align.max(round_by_factor(h as f32));
    if max_pixels > 0 && h_bar * w_bar > max_pixels {
        let beta = ((h as f32 * w as f32) / max_pixels as f32).sqrt();
        h_bar = align.max(floor_by_factor(h as f32 / beta));
        w_bar = align.max(floor_by_factor(w as f32 / beta));
    } else if min_pixels > 0 && h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f32 / (h as f32 * w as f32)).sqrt();
        h_bar = ceil_by_factor(h as f32 * beta);
        w_bar = ceil_by_factor(w as f32 * beta);
    }
    (w_bar, h_bar)
}

/// gemma-4's soft-token budget default (Gemma4ImageProcessor's `max_soft_tokens`).
pub const GEMMA4_SOFT_TOKENS: u32 = 280;
/// gemma-4 vision resize granularity: patch 16 x pool 3.
pub const GEMMA4_ALIGN: i64 = 48;

/// gemma-4's target size for a `width x height` picture (transformers'
/// `get_aspect_ratio_preserving_size`, term for term like gufo's `ResizedSize`:
/// double math, floor to the 48-multiple grid under the pooled-cell budget).
/// `None` when the picture cannot fit the budget at all — gufo throws there too.
pub fn gemma4_resized_size(width: i64, height: i64, soft_tokens: u32) -> Option<(i64, i64)> {
    if width <= 0 || height <= 0 || soft_tokens == 0 {
        return None;
    }
    const POOL: f64 = 3.0; // kPoolSize
    const PATCH: f64 = 16.0; // kPatchSize
    const SIDE: u64 = 48; // kSideMultiple = patch * pool
    let max_patches = soft_tokens as f64 * POOL * POOL;
    let target_pixels = max_patches * PATCH * PATCH;
    let factor = (target_pixels / (height as f64 * width as f64)).sqrt();
    let mut th = ((factor * height as f64 / SIDE as f64).floor() as u64) * SIDE;
    let mut tw = ((factor * width as f64 / SIDE as f64).floor() as u64) * SIDE;
    if th == 0 && tw == 0 {
        return None;
    }
    let max_side = soft_tokens as u64 * SIDE;
    if th == 0 {
        th = SIDE;
        tw = ((width / height) as u64 * SIDE).min(max_side);
    } else if tw == 0 {
        tw = SIDE;
        th = ((height / width) as u64 * SIDE).min(max_side);
    }
    if (th * tw) as f64 > target_pixels {
        return None;
    }
    Some((tw as i64, th as i64))
}

/// The picture's pixel size from its header - `sniff`'s four formats are the four readable
/// without a decoder; anything else never reaches here.
pub fn image_size(data: &[u8]) -> Result<(i64, i64), String> {
    let h = data;
    if h.len() >= 24 && h[..8] == *b"\x89PNG\r\n\x1a\n" {
        return Ok((be_u32(&h[16..20]) as i64, be_u32(&h[20..24]) as i64)); // IHDR
    }
    if h.len() >= 26 && h[..2] == *b"BM" {
        let (w, hh) = (le_i32(&h[18..22]), le_i32(&h[22..26])); // DIB: negative height = top-down
        return Ok((w as i64, hh.unsigned_abs() as i64));
    }
    if h.len() >= 10 && (h[..6] == *b"GIF87a" || h[..6] == *b"GIF89a") {
        return Ok((le_u16(&h[6..8]) as i64, le_u16(&h[8..10]) as i64));
    }
    if h.len() > 4 && h[..3] == [0xff, 0xd8, 0xff] {
        // JPEG: walk the markers to a start-of-frame one (0xC0..0xCF, minus DHT/DAC/JPG)
        let mut i = 2usize;
        while i + 9 <= h.len() {
            if h[i] != 0xff {
                i += 1; // padding between markers
                continue;
            }
            let m = h[i + 1];
            if (0xc0..=0xcf).contains(&m) && !matches!(m, 0xc4 | 0xc8 | 0xcc) {
                return Ok((
                    be_u16(&h[i + 7..i + 9]) as i64,
                    be_u16(&h[i + 5..i + 7]) as i64,
                ));
            }
            if m == 0xd8 || m == 0x01 || (0xd0..=0xd9).contains(&m) {
                i += 2; // markers without a length
                continue;
            }
            i += 2 + be_u16(&h[i + 2..i + 4]) as usize; // skip this segment
        }
        return Err("the JPEG has no start-of-frame marker".to_string());
    }
    Err("could not read the picture's size (not a PNG, JPEG, BMP or GIF?)".to_string())
}

fn be_u16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn le_i32(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

struct EncoderProc {
    child: Child,
    stdin: std::process::ChildStdin,
    lines: Receiver<String>,
}

impl EncoderProc {
    fn spawn(cfg: &VisionConfig) -> Result<Self, String> {
        let mut cmd = Command::new(&cfg.exe);
        cmd.arg("--mmproj").arg(&cfg.mmproj);
        if cfg.gpu {
            cmd.arg("--gpu");
        }
        if let Some(t) = cfg.threads {
            cmd.arg("--threads").arg(t.to_string());
        }
        if let Some(m) = cfg.max_image_tokens {
            cmd.arg("--max-tokens").arg(m.to_string());
        }
        if let Some(m) = cfg.min_image_tokens {
            cmd.arg("--min-tokens").arg(m.to_string());
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if !cfg.lib_dirs.is_empty() {
            let joined = cfg.lib_dirs.join(":");
            let prior = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let value = if prior.is_empty() {
                joined
            } else {
                format!("{joined}:{prior}")
            };
            cmd.env("LD_LIBRARY_PATH", value);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("vision: cannot start {}: {e}", cfg.exe.display()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "vision: the encoder has no stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "vision: the encoder has no stdout".to_string())?;
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break, // EOF or a read error: the process is gone
                    Ok(_) => {
                        let trimmed = line.trim_end().to_string();
                        if !trimmed.is_empty() && tx.send(trimmed).is_err() {
                            break; // nobody listening any more
                        }
                    }
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            lines: rx,
        })
    }

    /// One reply line, or `Err(())` on timeout/EOF (the caller treats that as death).
    fn reply(&mut self, timeout: Duration) -> Result<String, ()> {
        match self.lines.recv_timeout(timeout) {
            Ok(line) => Ok(line),
            Err(RecvTimeoutError::Timeout) => Err(()),
            Err(RecvTimeoutError::Disconnected) => Err(()),
        }
    }

    /// `QUIT` and reap; a lost QUIT (dead already, stdin closed) still reaps.
    fn shutdown(&mut self) {
        let _ = writeln!(self.stdin, "QUIT");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for EncoderProc {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// One encoded picture: the `.sve` file holding its single SVE1 record, and the record's grid.
#[derive(Clone, Debug)]
pub struct Cached {
    pub key: String,
    pub path: PathBuf,
    pub n: i64,
    pub nx: i64,
    pub ny: i64,
}

/// What a frontend needs to drive one GENI line: the engine's embeddings file, the `img_keys=`
/// value, and per-picture grids (for splicing exactly `n` image-pad tokens per picture).  The
/// native tower's variant carries the request's `@raw` frame (the pictures' bytes) and the size
/// predictions instead of a file; `combine` then holds the `@raw` marker.
#[derive(Debug)]
pub struct GeniPayload {
    pub combine: PathBuf,
    pub img_keys: String,
    pub pictures: Vec<Cached>,
    /// native mode: the encoded pictures, one after another, in prompt order
    pub raw_frame: Option<Vec<u8>>,
    /// native mode: the per-picture byte lengths of `raw_frame` (`img_bytes=`)
    pub lens: Vec<u64>,
    /// native mode: the predicted `w x h` list (`img_px=`), for the engine's drift check
    pub px: Option<String>,
}

enum EncErr {
    /// the encoder answered: this picture is refused, the process is fine
    Refused(String),
    /// no answer (timeout/EOF): the process is untrustworthy, respawn and retry once
    Dead(String),
}

struct State {
    live: Option<EncoderProc>,
    cache: HashMap<String, Cached>,
    /// LRU: front = most recently used; eviction deletes the `.sve`
    order: VecDeque<String>,
    /// Request artifacts (temporary `.img` inputs and combine files) are tracked so an on-demand
    /// eviction can remove them too; they are recreated on the next request.
    artifacts: HashSet<PathBuf>,
    /// V4 (docs/VIDEO.md): the videos' frames, keyed by the whole-video key —
    /// a multi-turn re-reference of the same video reuses them instead of
    /// re-extracting (the ffmpeg pass is the expensive part; the per-frame
    /// grid/row caches hit anyway). LRU-bounded like the picture cache.
    videos: HashMap<String, Vec<Vec<u8>>>,
    vorder: VecDeque<String>,
    /// the byte footprint of `videos` (every frame of every cached video),
    /// tracked at the mutation points so the cache's occupation is observable
    /// without walking the map.
    vbytes: i64,
    /// the encoder's SVE width (`READY <out_dim>`), known after the first spawn
    out_dim: Option<i64>,
    /// native mode: the engine tower's geometry constants (align, min_tokens, max_tokens), from
    /// its `VGEOM` answer; the server's resize predictor needs them before the first picture
    geom: Option<(i64, i64, i64)>,
}

impl State {
    fn touch(&mut self, key: &str) {
        self.order.retain(|k| k != key);
        self.order.push_front(key.to_string());
    }

    fn evict(&mut self, cap: usize) {
        while self.order.len() > cap {
            let Some(old) = self.order.pop_back() else {
                break;
            };
            if let Some(c) = self.cache.remove(&old) {
                if !c.path.as_os_str().is_empty() {
                    let _ = std::fs::remove_file(c.path);
                }
            }
        }
    }
}

/// The server's handle on the encoder: one process, serialized under a single lock (which the
/// one-pipe protocol requires anyway), content-addressed picture cache in front of it.
pub struct VisionEncoder {
    cfg: VisionConfig,
    dir: PathBuf,
    state: Mutex<State>,
}

/// Exact Pixtral longest-edge target size matching `nemochonk_vision.cu::pixtral_target_size`
/// and `llama.cpp` `mtmd_image_preprocessor_longest_edge` (`bicubic_opencv`, `round_half_even`).
/// Returns `(resized_w, resized_h, n_rows)` where `n_rows = (pw/align)*(ph/align) + (ph/align) - 1`.
pub fn pixtral_resized_size(
    in_w: i64,
    in_h: i64,
    longest_edge: i64,
    align: i64,
) -> (i64, i64, i64) {
    let mut w = in_w.max(1);
    let mut h = in_h.max(1);
    let ratio = (w.max(h) as f64) / (longest_edge.max(1) as f64);
    if ratio > 1.0 {
        w = ((w as f64) / ratio).round_ties_even().max(1.0) as i64;
        h = ((h as f64) / ratio).round_ties_even().max(1.0) as i64;
    }
    let n_side = (longest_edge + align - 1) / align;
    let max_pixels = (n_side * align) * (n_side * align);
    let le = longest_edge.min(w.max(h));
    let scale = (le as f32 / w as f32).min(le as f32 / h as f32);
    let ceil_align = |x: f32| -> i64 { ((x / align as f32).ceil() as i64 * align).max(align) };
    let floor_align = |x: f32| -> i64 { ((x / align as f32).floor() as i64 * align).max(align) };
    let mut w_bar = ceil_align(w as f32 * scale);
    let mut h_bar = ceil_align(h as f32 * scale);
    if w_bar * h_bar > max_pixels {
        let beta = ((h as f32) * (w as f32) / (max_pixels as f32)).sqrt();
        h_bar = floor_align(h as f32 / beta);
        w_bar = floor_align(w as f32 / beta);
    }
    let px = w_bar / align;
    let py = h_bar / align;
    (w_bar, h_bar, px * py + py - 1)
}

impl VisionEncoder {
    pub fn new(cfg: VisionConfig) -> Result<Self, String> {
        let dir = cfg.cache_dir.clone().unwrap_or_else(|| {
            std::env::temp_dir().join(format!("talus-vision-{}", std::process::id()))
        });
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("vision: cannot create cache dir {}: {e}", dir.display()))?;
        // the engine's GENI line and the encoder's ENC line are both space-split protocols: a
        // cache dir with a space (an odd $TMPDIR) would silently misparse a file path
        if dir.display().to_string().contains(' ') {
            return Err(format!(
                "vision: cache dir {} holds a space: the encoder and engine protocols split their lines at spaces",
                dir.display()
            ));
        }
        Ok(Self {
            cfg,
            dir,
            state: Mutex::new(State {
                live: None,
                cache: HashMap::new(),
                order: VecDeque::new(),
                artifacts: HashSet::new(),
                videos: HashMap::new(),
                vorder: VecDeque::new(),
                vbytes: 0,
                out_dim: None,
                geom: None,
            }),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Entries held and the configured cap of the server's picture cache -
    /// what the `/v1/talus/status` `vision` object reports beside the engine's
    /// row cache.  Native mode's entries are in-RAM geometry records; the
    /// subprocess encoder's are backed by `.sve` files on disk.  In either
    /// mode an entry spares an encode pass; only the second costs disk.
    pub fn cache_stats(&self) -> (usize, usize) {
        let st = self.state.lock().unwrap();
        (st.cache.len(), self.cfg.cache_entries)
    }

    /// Entries held in the V4 whole-video frame cache, and the configured cap
    /// (the same cap as the picture cache) — what the `/v1/talus/status`
    /// `vision` object reports beside the picture cache.
    pub fn video_cache_stats(&self) -> (usize, usize) {
        let st = self.state.lock().unwrap();
        (st.videos.len(), self.cfg.cache_entries)
    }

    /// The byte footprint of the V4 whole-video frame cache: every frame of
    /// every cached video.  Tracked at the mutation points, so this reads the
    /// cache's occupation without walking the map.
    pub fn video_cache_bytes(&self) -> Option<i64> {
        let st = self.state.lock().unwrap();
        if st.videos.is_empty() {
            return None;
        }
        Some(st.vbytes)
    }

    /// Whether the engine's own tower encodes (native), rather than a
    /// subprocess writing `.sve` files.
    pub fn is_native(&self) -> bool {
        self.cfg.native
    }

    /// The vision contract family (`""` = qwen/Strata, `"nemochonk"` = Mistral 5 Pixtral,
    /// `"gemma4"` = gemma-4's markers + aspect-preserving resize).
    pub fn family(&self) -> &str {
        &self.cfg.family
    }

    /// The run config's `"video"` block: `Some` when video input is configured
    /// (docs/VIDEO.md).  Video works in native mode only.
    pub fn video_config(&self) -> Option<&crate::ffmpeg::VideoConfig> {
        self.cfg.video.as_ref()
    }

    /// The video's frames, when this process has already extracted this exact
    /// video (docs/VIDEO.md, V4): keyed by the whole-video key the GENI line
    /// carries as `vid_keys=`.  A hit spares the ffmpeg pass on a multi-turn
    /// re-reference; the per-frame grid/row caches hit anyway, but extraction
    /// is the expensive part.
    pub fn video_frames(&self, key: &str) -> Option<Vec<Vec<u8>>> {
        let mut st = self.state.lock().unwrap();
        let held = st.videos.get(key)?.clone();
        st.vorder.retain(|k| k != key);
        st.vorder.push_front(key.to_string());
        Some(held)
    }

    /// Register the frames of a video this request extracted, LRU-bounded by both
    /// `cache_entries` and (when non-zero) `video_cache_mib`.
    pub fn store_video_frames(&self, key: &str, frames: Vec<Vec<u8>>) {
        let mut st = self.state.lock().unwrap();
        let nbytes: i64 = frames.iter().map(|f| f.len() as i64).sum();
        if let Some(prev) = st.videos.insert(key.to_string(), frames) {
            let prev_bytes: i64 = prev.iter().map(|f| f.len() as i64).sum();
            st.vbytes = st.vbytes.saturating_sub(prev_bytes);
        }
        st.vbytes = st.vbytes.saturating_add(nbytes);
        st.vorder.retain(|k| k != key);
        st.vorder.push_front(key.to_string());
        let cap_bytes = (self.cfg.video_cache_mib as i64).saturating_mul(1 << 20);
        while st.vorder.len() > self.cfg.cache_entries
            || (cap_bytes > 0 && st.vbytes > cap_bytes && st.vorder.len() > 1)
        {
            let Some(old) = st.vorder.pop_back() else {
                break;
            };
            if let Some(old_frames) = st.videos.remove(&old) {
                let evicted: i64 = old_frames.iter().map(|f| f.len() as i64).sum();
                st.vbytes = st.vbytes.saturating_sub(evicted);
            }
        }
    }

    /// Reclaims up to `target_bytes` (`0` = all) from the in-RAM video frame cache in LRU order,
    /// returning the bytes freed.
    pub fn shrink_video_cache(&self, target_bytes: u64) -> u64 {
        let mut st = self.state.lock().unwrap();
        let mut freed = 0u64;
        while !st.vorder.is_empty() && (target_bytes == 0 || freed < target_bytes) {
            let Some(old) = st.vorder.pop_back() else {
                break;
            };
            if let Some(old_frames) = st.videos.remove(&old) {
                let evicted: i64 = old_frames.iter().map(|f| f.len() as i64).sum();
                st.vbytes = st.vbytes.saturating_sub(evicted);
                freed = freed.saturating_add(evicted.max(0) as u64);
            }
        }
        freed
    }

    /// What the picture cache's entries physically are: `files` when a
    /// subprocess encoder has them as `.sve` records on disk, `ram` when
    /// native mode keeps only geometry.  The same count in both modes; only
    /// `files` costs disk.
    pub fn picture_store(&self) -> &'static str {
        if self.cfg.native {
            "ram"
        } else {
            "files"
        }
    }

    /// The cache directory's bytes, the footprint a `files` store's entries
    /// actually occupy.  The directory holds at most one record per cached
    /// picture plus the combine files, so the entry cap bounds the walk; a
    /// file that vanishes mid-read (an eviction) simply contributes nothing
    /// to a figure that is a point-in-time measurement anyway.  `None` for
    /// native mode, which owns no bytes, and for an unreadable directory.
    pub fn cache_disk_bytes(&self) -> Option<u64> {
        if self.cfg.native {
            return None;
        }
        let entries = std::fs::read_dir(&self.dir).ok()?;
        Some(
            entries
                .filter_map(|e| e.ok())
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum(),
        )
    }

    /// Clear picture, combine-file, and whole-video caches without stopping the encoder.
    ///
    /// The encoder process (and therefore its loaded weights) and the native tower stay alive.
    /// Callers must hold the server request quiescence gate: a request may still be consuming a
    /// combine file after `encode_request` has released the state lock.
    pub fn clear_cache(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for (_, cached) in st.cache.drain() {
            if !cached.path.as_os_str().is_empty() {
                let _ = std::fs::remove_file(cached.path);
            }
        }
        st.order.clear();
        for path in st.artifacts.drain() {
            let _ = std::fs::remove_file(path);
        }
        st.videos.clear();
        st.vorder.clear();
        st.vbytes = 0;

        // Also clean stale files from an earlier process or a failed encode. The cache directory
        // is dedicated to these two suffixes; unrelated operator files are left alone. The
        // request quiescence gate makes this safe even for a combine file still in use.
        if let Ok(entries) = std::fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if matches!(
                    path.extension().and_then(|e| e.to_str()),
                    Some("sve" | "img")
                ) {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        // `live`, `out_dim`, and `geom` deliberately survive: they describe the loaded encoder
        // and its geometry, not cached pictures.
    }

    /// Fetch an image's bytes (data URL, `file://`, `http(s)://` via curl, or a plain path) under
    /// this encoder's fetch timeout — the frontend's intake, so a slow image host costs this
    /// request its own time, not the encoder's `ENC` clock.
    pub fn fetch(&self, source: &str) -> Result<Vec<u8>, String> {
        fetch_bytes(source, self.cfg.enc_timeout_secs)
    }

    /// The encoder's embedding width once spawned (the engine verifies it equals `n_embd` when it
    /// reads the records; this lets the frontend warn early).
    pub fn out_dim(&self) -> Option<i64> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).out_dim
    }

    /// Encode a whole request's pictures (in prompt order) and build its combine file under one
    /// lock, so no eviction can delete a part between encoding and concatenation.  Native mode
    /// (the tower in the engine): no encoder, no files - the pictures become the request's `@raw`
    /// frame, and `geom` is the engine tower's geometry (align, min_tokens, max_tokens) for this
    /// server's resize predictor, asked for once through `geom_of` and kept.
    pub fn encode_request(
        &self,
        images: &[Vec<u8>],
        geom_of: impl FnOnce() -> Result<(i64, i64, i64), String>,
    ) -> Result<GeniPayload, String> {
        if images.is_empty() {
            return Err("vision: a picture request with no pictures".to_string());
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.cfg.native {
            return self.encode_native(&mut st, images, geom_of);
        }
        let mut pictures = Vec::with_capacity(images.len());
        for bytes in images {
            pictures.push(self.encode_locked(&mut st, bytes)?);
        }
        let combine = self.combine_locked(&mut st, &pictures)?;
        Ok(GeniPayload {
            img_keys: pictures
                .iter()
                .map(|p| p.key.as_str())
                .collect::<Vec<_>>()
                .join(","),
            combine,
            pictures,
            raw_frame: None,
            lens: Vec::new(),
            px: None,
        })
    }

    /// The native tower's picture path: normalize (the child encoder's format rules apply
    /// unchanged - `sniff`ed upstream), predict the tower's resize for the token count, and hand
    /// back the request's `@raw` frame.  The engine row-caches what its tower has already
    /// computed, keyed by the picture key carried here (`--vision-rows-mib`), so a repeat
    /// sighting skips the encode; only the geometry - the picture's grid - is cached on this
    /// side.
    fn encode_native(
        &self,
        st: &mut State,
        images: &[Vec<u8>],
        geom_of: impl FnOnce() -> Result<(i64, i64, i64), String>,
    ) -> Result<GeniPayload, String> {
        if st.geom.is_none() {
            st.geom = Some(geom_of()?);
        }
        let (align, min_t, max_t) = st.geom.unwrap();
        let is_nemochonk = self.cfg.family == "nemochonk";
        let is_inkling2 = self.cfg.family == "inkling2";
        // gemma-4's contract ignores the token limits' pixel bounds: one fixed
        // soft-token budget (`max_tokens` overrides it), aspect-preserving grid.
        let g4 = self.cfg.family == "gemma4";
        let budget = self
            .cfg
            .max_image_tokens
            .map(|n| n as u32)
            .unwrap_or(GEMMA4_SOFT_TOKENS);
        // the vision section's min_tokens/max_tokens override the tower's, as --min-tokens/
        // --max-tokens do for the child encoder
        let min_t = self.cfg.min_image_tokens.map(|n| n as i64).unwrap_or(min_t);
        let max_t = self.cfg.max_image_tokens.map(|n| n as i64).unwrap_or(max_t);
        let mut pictures = Vec::with_capacity(images.len());
        let mut frame = Vec::new();
        let mut lens = Vec::with_capacity(images.len());
        let mut px = Vec::with_capacity(images.len());
        for bytes in images {
            let key = picture_key(bytes);
            if !st.cache.contains_key(&key) {
                let (w, h) = image_size(bytes)?;
                let (pw, ph, n) = if is_nemochonk {
                    // For nemochonk, VGEOM carries (align=28, longest_edge=1540, max_tokens=3079).
                    pixtral_resized_size(w, h, min_t, align)
                } else if is_inkling2 {
                    // For inkling2, VGEOM carries (align=40, max_side=640, max_tokens=256).
                    let max_side = min_t.max(align);
                    let (mut sw, mut sh) = (w, h);
                    if sw.max(sh) > max_side {
                        let scale = (max_side as f64) / (sw.max(sh) as f64);
                        sw = ((sw as f64 * scale).round() as i64).max(1);
                        sh = ((sh as f64 * scale).round() as i64).max(1);
                    }
                    let pw = ((sw + align - 1) / align) * align;
                    let ph = ((sh + align - 1) / align) * align;
                    (pw, ph, (pw / align) * (ph / align))
                } else if g4 {
                    let (pw, ph) = gemma4_resized_size(w, h, budget).ok_or_else(|| {
                        "vision: the picture cannot fit the token budget".to_string()
                    })?;
                    (pw, ph, (pw / align) * (ph / align))
                } else {
                    let (pw, ph) =
                        smart_resize(w, h, align, min_t * align * align, max_t * align * align);
                    (pw, ph, (pw / align) * (ph / align))
                };
                st.cache.insert(
                    key.clone(),
                    Cached {
                        key: key.clone(),
                        path: PathBuf::new(),
                        n,
                        nx: pw / align,
                        ny: ph / align,
                    },
                );
            }
            st.touch(&key);
            let c = &st.cache[&key];
            // (n, nx, ny) is the grid; the frame carries the encoded bytes, so no rows travel
            pictures.push(Cached {
                path: PathBuf::new(),
                ..c.clone()
            });
            px.push(format!("{}x{}", c.nx * align, c.ny * align));
            frame.extend_from_slice(bytes);
            lens.push(bytes.len() as u64);
            st.evict(self.cfg.cache_entries);
        }
        Ok(GeniPayload {
            combine: PathBuf::from("@raw"),
            img_keys: pictures
                .iter()
                .map(|p| p.key.as_str())
                .collect::<Vec<_>>()
                .join(","),
            pictures,
            raw_frame: Some(frame),
            lens,
            px: Some(px.join(",")),
        })
    }

    /// One picture: cache hit, or an `ENC` against the (respawned-on-death) encoder.
    fn encode_locked(&self, st: &mut State, bytes: &[u8]) -> Result<Cached, String> {
        let key = picture_key(bytes);
        if st.cache.contains_key(&key) {
            st.touch(&key);
            return Ok(st.cache[&key].clone());
        }
        let img = self.dir.join(format!("{key}.img"));
        let sve = self.dir.join(format!("{key}.sve"));
        st.artifacts.insert(img.clone());
        std::fs::write(&img, bytes).map_err(|e| {
            format!(
                "vision: cannot write the picture file {}: {e}",
                img.display()
            )
        })?;
        let mut result = self.enc_once(st, &img, &sve, &key);
        if let Err(EncErr::Dead(first)) = result {
            // respawn once: an encoder that died on this line is given a clean process
            if let Some(mut dead) = st.live.take() {
                let _ = dead.child.kill();
                let _ = dead.child.wait();
            }
            result = match self.enc_once(st, &img, &sve, &key) {
                Err(EncErr::Dead(second)) => Err(EncErr::Refused(format!(
                    "vision: the encoder died encoding a picture twice ({first}; then {second})"
                ))),
                other => other,
            };
        }
        let _ = std::fs::remove_file(&img);
        st.artifacts.remove(&img);
        let (n, nx, ny) = match result {
            Ok(v) => v,
            Err(EncErr::Refused(m) | EncErr::Dead(m)) => return Err(m),
        };
        let cached = Cached {
            key: key.clone(),
            path: sve,
            n,
            nx,
            ny,
        };
        st.cache.insert(key.clone(), cached.clone());
        st.touch(&key);
        st.evict(self.cfg.cache_entries);
        Ok(cached)
    }

    /// One `ENC`/reply exchange; `Err(Dead)` marks the process for respawn.
    fn enc_once(
        &self,
        st: &mut State,
        img: &Path,
        sve: &Path,
        key: &str,
    ) -> Result<(i64, i64, i64), EncErr> {
        if st.live.is_none() {
            let mut proc = EncoderProc::spawn(&self.cfg).map_err(EncErr::Refused)?;
            let line = proc
                .reply(Duration::from_secs(self.cfg.ready_timeout_secs))
                .map_err(|_| {
                    EncErr::Dead(format!(
                        "vision: the encoder gave no READY within {} s ({}? mmproj load)",
                        self.cfg.ready_timeout_secs,
                        self.cfg.mmproj.display()
                    ))
                })?;
            match line.split_whitespace().next() {
                Some("READY") => {
                    st.out_dim = line.split_whitespace().nth(1).and_then(|w| w.parse().ok());
                }
                Some("ERR") => {
                    return Err(EncErr::Refused(format!(
                        "vision: the encoder could not start: {}",
                        line.trim_start_matches("ERR").trim()
                    )))
                }
                _ => {
                    return Err(EncErr::Refused(format!(
                        "vision: the encoder's first line was not READY ({line})"
                    )))
                }
            }
            st.live = Some(proc);
        }
        let proc = st.live.as_mut().expect("live set above");
        // the protocol splits at the LAST space: our out path is a hex basename, clean either way
        let cmd = format!("ENC {} {}", img.display(), sve.display());
        if writeln!(proc.stdin, "{cmd}")
            .and_then(|_| proc.stdin.flush())
            .is_err()
        {
            return Err(EncErr::Dead(
                "vision: the encoder's stdin is closed".to_string(),
            ));
        }
        let line = match proc.reply(Duration::from_secs(self.cfg.enc_timeout_secs)) {
            Ok(l) => l,
            Err(()) => {
                let why = match proc.child.try_wait() {
                    Ok(Some(code)) => format!("exited {code}"),
                    Ok(None) => format!("silent for {} s", self.cfg.enc_timeout_secs),
                    Err(_) => "unreachable".to_string(),
                };
                return Err(EncErr::Dead(format!(
                    "vision: the encoder {why} while encoding picture {key}"
                )));
            }
        };
        let mut it = line.split_whitespace();
        match it.next() {
            Some("OK") => {
                let (ns, nxs, nys) = (it.next(), it.next(), it.next());
                let tri = (
                    ns.and_then(|s| s.parse::<i64>().ok()),
                    nxs.and_then(|s| s.parse::<i64>().ok()),
                    nys.and_then(|s| s.parse::<i64>().ok()),
                );
                let (n, nx, ny) = match tri {
                    (Some(n), Some(nx), Some(ny)) => (n, nx, ny),
                    _ => {
                        return Err(EncErr::Refused(format!(
                            "vision: malformed OK from the encoder ({line})"
                        )))
                    }
                };
                if n < 1 || nx < 1 || ny < 1 || nx * ny != n {
                    return Err(EncErr::Refused(format!(
                        "vision: the encoder reported an impossible grid {nx}x{ny}={n}"
                    )));
                }
                Ok((n, nx, ny))
            }
            Some("ERR") => Err(EncErr::Refused(format!(
                "vision: {}",
                line.trim_start_matches("ERR").trim()
            ))),
            _ => Err(EncErr::Refused(format!(
                "vision: unexpected encoder reply ({line})"
            ))),
        }
    }

    /// Concatenate the pictures' SVE records into one file named for their content hash. Written
    /// only if absent; the engine opens it later, after the caller's lock is long gone. The path is
    /// tracked so explicit cache eviction can remove it after the request quiescence gate closes.
    /// Callers that must keep parts from being evicted hold the state lock across this.
    fn combine_locked(&self, st: &mut State, pictures: &[Cached]) -> Result<PathBuf, String> {
        let mut buf: Vec<u8> = Vec::new();
        for p in pictures {
            let mut f = std::fs::File::open(&p.path).map_err(|e| {
                format!(
                    "vision: picture {} vanished from the cache before its request was built ({e})",
                    p.key
                )
            })?;
            f.read_to_end(&mut buf)
                .map_err(|e| format!("vision: cannot read {}: {e}", p.path.display()))?;
        }
        let path = self.dir.join(format!(
            "com-{}.sve",
            sha256_hex(&buf).chars().take(32).collect::<String>()
        ));
        if !path.exists() {
            std::fs::write(&path, &buf).map_err(|e| {
                format!(
                    "vision: cannot write the combine file {}: {e}",
                    path.display()
                )
            })?;
        }
        st.artifacts.insert(path.clone());
        Ok(path)
    }

    /// The GENI embeddings argument for a picture list that was already encoded (used by tests
    /// and, later, by the frontend's retry path).
    pub fn combine_of(&self, pictures: &[Cached]) -> Result<PathBuf, String> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.combine_locked(&mut guard, pictures)
    }
}

impl Drop for VisionEncoder {
    fn drop(&mut self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut proc) = st.live.take() {
            proc.shutdown();
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // crosses several block boundaries
        assert_eq!(
            sha256_hex(&[b'a'; 1000]),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
        );
        // the padding edge: 55 + 0x80 + 8 length bytes fill exactly one block
        assert_eq!(
            sha256_hex(&[0x61u8; 55]),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
        );
    }

    #[test]
    fn picture_key_is_engine_shaped() {
        let k = picture_key(b"a");
        assert_eq!(k.len(), 16);
        assert!(k.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(k, picture_key(b"a"));
        assert_ne!(k, picture_key(b"b"));
        // the engine reads it as strtoull base 16: no prefix, fits a u64
        assert!(u64::from_str_radix(&k, 16).is_ok());
    }

    #[test]
    fn base64_basic() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVsbG8").unwrap(), b"hello"); // no padding
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("-_Tg==").unwrap(), vec![0xfb, 0xf4, 0xe0]); // URL-safe alphabet
        assert_eq!(base64_decode("aGVsbG8=\n").unwrap(), b"hello"); // wrapped payload
        assert_eq!(base64_decode("///="), Some(vec![0xff, 0xff]));
        assert_eq!(base64_decode("a"), None); // one leftover sextet
        assert_eq!(base64_decode("aGVsbG8=x"), None); // junk after padding
        assert_eq!(base64_decode("??"), None);
    }

    #[test]
    fn data_url_shape() {
        let d = decode_data_url("data:image/png;base64,aGVsbG8=").unwrap();
        assert_eq!(d, b"hello");
        assert!(decode_data_url("https://x/y").is_none());
        assert!(decode_data_url("data:image/png;base64,??!").is_none());
    }

    #[test]
    fn sniff_recognises_supported_and_webp() {
        assert_eq!(sniff(&[0xff, 0xd8, 0xff, 0xe0]).unwrap(), "jpeg");
        assert_eq!(sniff(&[0x89, b'P', b'N', b'G', 0, 0]).unwrap(), "png");
        assert_eq!(sniff(&[b'B', b'M', 1, 2]).unwrap(), "bmp");
        assert_eq!(sniff(b"GIF89a123456").unwrap(), "gif");
        let mut webp = *b"RIFF\x00\x00\x00\x00WEBPVP8 ";
        webp[4..8].copy_from_slice(&42u32.to_le_bytes());
        let e = sniff(&webp).unwrap_err();
        assert!(e.contains("WebP"), "{e}");
        let e = sniff(b"PDF-1.4xxxx").unwrap_err();
        assert!(e.contains("unrecognised"), "{e}");
    }

    #[test]
    fn combine_key_is_content_not_size() {
        // the PR #7 collision, as a regression test: two records of identical length, different
        // content, must not name the same combine file
        let a = vec![0u8; 512];
        let mut b = vec![0u8; 512];
        b[7] = 1;
        let na = sha256_hex(&a);
        let nb = sha256_hex(&b);
        assert_eq!(a.len(), b.len());
        assert_ne!(na, nb);
    }

    #[test]
    fn vision_config_parses_and_demands_paths() {
        let ok = JsonValue::parse(
            r#"{"exe":"/x/strata-vision-hip","mmproj":"/m/mmproj.gguf","gpu":true,
                "max_tokens":1024,"lib_dirs":["/opt/hip"]}"#,
        )
        .unwrap();
        let c = VisionConfig::from_json(&ok).unwrap();
        assert_eq!(c.exe, PathBuf::from("/x/strata-vision-hip"));
        assert!(c.gpu);
        assert_eq!(c.max_image_tokens, Some(1024));
        assert_eq!(c.lib_dirs, vec!["/opt/hip".to_string()]);
        assert_eq!(c.cache_entries, 64);
        let missing = JsonValue::parse(r#"{"mmproj":"/m/x"}"#).unwrap();
        let e = VisionConfig::from_json(&missing).unwrap_err();
        assert!(e.contains("exe"), "{e}");
        let scalar = JsonValue::parse("7").unwrap();
        assert!(VisionConfig::from_json(&scalar).is_err());
    }

    #[test]
    fn encode_against_a_fake_encoder() {
        // a python script speaks READY/OK/QUIT and writes a real SVE1 record: the actual mmproj is
        // not needed to exercise the protocol, the cache, and the respawn-on-death path
        let dir = std::env::temp_dir().join(format!("talus-vision-test-{}", std::process::id()));
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::create_dir_all(&dir).unwrap();
        let fake = dir.join("fake.py");
        let die_once = dir.join("die-once");
        std::fs::write(
            &fake,
            // Rust-source column 0: Python indentation is literal here (the fake runs unmodified)
            r#"#!/usr/bin/env python3
import os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIE = os.path.join(HERE, "die-once")

def out(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

out("READY 2560 own")
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line.startswith("ENC "):
        out("ERR confused")
        continue
    dst = line.split(" ")[-1]
    if os.path.exists(DIE):
        os.remove(DIE)
        sys.exit(9)
    with open(dst, "wb") as f:
        f.write(struct.pack("<5i", 0x31455653, 4, 2, 2, 2560))
        f.write(b"\x00" * (4 * 2560 * 4))
    out("OK 4 2 2 1")
"#,
        )
        .unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cfg = VisionConfig {
            exe: fake.clone(),
            mmproj: PathBuf::from("/no/mmproj"),
            cache_dir: Some(dir.clone()),
            enc_timeout_secs: 20,
            ..Default::default()
        };
        let enc = VisionEncoder::new(cfg).unwrap();
        let pic = vec![7u8; 40];
        let key1 = picture_key(&pic);
        let payload = enc
            .encode_request(std::slice::from_ref(&pic), || Ok((32, 8, 4096)))
            .unwrap();
        assert_eq!(payload.pictures[0].n, 4);
        assert_eq!(payload.img_keys, key1);
        assert!(payload.combine.exists());
        // cache hit: the same bytes reuse the same record file without a second ENC
        let again = enc
            .encode_request(std::slice::from_ref(&pic), || Ok((32, 8, 4096)))
            .unwrap();
        assert_eq!(again.pictures[0].path, payload.pictures[0].path);
        assert_eq!(enc.out_dim(), Some(2560));
        // death mid-picture: the encoder exits(9) at the ENC (after its READY), and the retry
        // against a fresh spawn must succeed
        std::fs::write(&die_once, "x").unwrap();
        let third = enc
            .encode_request(&[vec![9u8; 31]], || Ok((32, 8, 4096)))
            .unwrap();
        assert_eq!(third.pictures[0].n, 4);
        assert!(!die_once.exists());

        // Explicit eviction removes both the tracked combine artifact and cached SVE records,
        // while leaving the loaded encoder process and its reported geometry alive.
        let combine = payload.combine.clone();
        let picture = payload.pictures[0].path.clone();
        let third_picture = third.pictures[0].path.clone();
        let stale = dir.join("stale.img");
        let operator_file = dir.join("operator.txt");
        std::fs::write(&stale, b"stale").unwrap();
        std::fs::write(&operator_file, b"keep").unwrap();
        enc.clear_cache();
        assert!(!combine.exists());
        assert!(!picture.exists());
        assert!(!third_picture.exists());
        assert!(!stale.exists());
        assert!(operator_file.exists());
        assert_eq!(enc.cache_stats().0, 0);
        assert_eq!(enc.out_dim(), Some(2560));
        drop(enc);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn video_frame_cache_is_keyed_by_the_whole_video_key() {
        // V4 (docs/VIDEO.md): the video cache is content-addressed by the whole
        // video's key (`vid_keys=`): a stored video's frames come back verbatim,
        // an unknown key misses, and the LRU cap evicts the oldest video.
        let cfg = VisionConfig {
            cache_entries: 1,
            ..Default::default()
        };
        let enc = VisionEncoder::new(cfg).unwrap();
        assert!(enc.video_frames("vid-one").is_none());
        let frames = vec![vec![1u8; 4], vec![2u8; 6]];
        enc.store_video_frames("vid-one", frames.clone());
        let held = enc.video_frames("vid-one").unwrap();
        assert_eq!(held.len(), 2);
        let mut total = 0usize;
        for f in &held {
            total += f.len();
        }
        assert_eq!(total, 10);
        // the byte footprint tracks the stored video (4 + 6 bytes), and the
        // entry count / cap are observable (docs/VIDEO.md V5 observability)
        let (vc_n, vc_cap) = enc.video_cache_stats();
        assert_eq!(vc_n, 1);
        assert_eq!(vc_cap, 1);
        let vbytes1 = enc.video_cache_bytes().unwrap_or(0i64);
        assert_eq!(vbytes1, 10);
        // cap 1: the second video evicts the first
        enc.store_video_frames("vid-two", vec![vec![3u8; 8]]);
        assert!(enc.video_frames("vid-one").is_none());
        assert!(enc.video_frames("vid-two").is_some());
        // the evicted video's bytes left the footprint (8 bytes remain)
        let vbytes2 = enc.video_cache_bytes().unwrap_or(0i64);
        assert_eq!(vbytes2, 8);
        // overwriting an existing key replaces its byte count without leaking
        enc.store_video_frames("vid-two", vec![vec![4u8; 5]]);
        assert_eq!(enc.video_cache_bytes().unwrap_or(0), 5);
        // shrink_video_cache(0) drains everything and reports exact freed bytes
        assert_eq!(enc.shrink_video_cache(0), 5);
        assert_eq!(enc.video_cache_stats().0, 0);
        assert_eq!(enc.video_cache_bytes(), None);
    }

    #[test]
    fn video_cache_hit_updates_lru_order_and_partial_shrink() {
        let dir =
            PathBuf::from("/tmp/opencode").join(format!("talus_vid_lru_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = VisionConfig {
            cache_dir: Some(dir.clone()),
            cache_entries: 2,
            ..VisionConfig::default()
        };
        let enc = VisionEncoder::new(cfg).unwrap();
        enc.store_video_frames("a", vec![vec![1u8; 4]]);
        enc.store_video_frames("b", vec![vec![2u8; 6]]);
        // Touch "a" so "b" becomes LRU and gets evicted on insert of "c".
        assert!(enc.video_frames("a").is_some());
        enc.store_video_frames("c", vec![vec![3u8; 8]]);
        assert!(enc.video_frames("b").is_none());
        assert!(enc.video_frames("a").is_some());
        assert!(enc.video_frames("c").is_some());
        // Partial shrink evicts LRU ("a" is oldest after checking "c" last).
        assert_eq!(enc.shrink_video_cache(4), 4);
        assert_eq!(enc.video_cache_bytes().unwrap_or(0), 8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn smart_resize_matches_the_tower() {
        // every pair below is a same-tree reference tower's answer (talus-vision-selftest with
        // align 32, token limits 8..4096): the predictor must agree with the tower bit for bit,
        // including the min/max-pixel beta paths (300x200 upscaling, 9999x32 downscaling)
        let (align, min_t, max_t) = (32i64, 8i64, 4096i64);
        let resize = |w: i64, h: i64| {
            let (pw, ph) = smart_resize(w, h, align, min_t * align * align, max_t * align * align);
            (pw, ph, (pw / align) * (ph / align))
        };
        assert_eq!(resize(480, 320), (480, 320, 150));
        assert_eq!(resize(1568, 1024), (1568, 1024, 1568));
        assert_eq!(resize(400, 300), (416, 288, 117));
        assert_eq!(resize(1000, 750), (992, 736, 713));
        assert_eq!(resize(512, 512), (512, 512, 256));
        assert_eq!(resize(1536, 1536), (1536, 1536, 2304));
        assert_eq!(resize(9999, 32), (9984, 32, 312));
        assert_eq!(resize(300, 200), (288, 192, 54));
        assert_eq!(resize(400, 260), (416, 256, 104));
    }

    #[test]
    fn image_size_reads_the_four_formats() {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&[0, 0, 0, 13, b'I', b'H', b'D', b'R']);
        png.extend_from_slice(&400u32.to_be_bytes());
        png.extend_from_slice(&300u32.to_be_bytes());
        assert_eq!(image_size(&png).unwrap(), (400, 300));
        let mut bmp = b"BM".to_vec();
        bmp.extend_from_slice(&[0u8; 16]); // size(4)+reserved(4)+offset(4)+DIB size(4): up to 18
        bmp[2..6].copy_from_slice(&62u32.to_le_bytes());
        bmp.extend_from_slice(&400i32.to_le_bytes());
        bmp.extend_from_slice(&(-260i32).to_le_bytes()); // top-down DIB: negative height
        assert_eq!(image_size(&bmp).unwrap(), (400, 260));
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&640u16.to_le_bytes());
        gif.extend_from_slice(&480u16.to_le_bytes());
        assert_eq!(image_size(&gif).unwrap(), (640, 480));
        // a JPEG with an APP0 before the SOF: the walk must skip it
        let mut jpg = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10];
        jpg.extend_from_slice(&[0u8; 14]);
        jpg.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 0x08]);
        jpg.extend_from_slice(&200u16.to_be_bytes()); // height first
        jpg.extend_from_slice(&300u16.to_be_bytes());
        assert_eq!(image_size(&jpg).unwrap(), (300, 200));
    }

    #[test]
    fn native_encode_frames_the_request_without_the_encoder() {
        let dir = std::env::temp_dir().join(format!("talus-vision-native-{}", std::process::id()));
        let cfg = VisionConfig {
            mmproj: PathBuf::from("/no/mmproj"),
            native: true,
            cache_dir: Some(dir.clone()),
            ..Default::default()
        };
        let enc = VisionEncoder::new(cfg).unwrap();
        // a 480x320 "PNG" (header only: the native path never decodes, it frames the bytes)
        let mut pic = b"\x89PNG\r\n\x1a\n".to_vec();
        pic.extend_from_slice(&[0, 0, 0, 13, b'I', b'H', b'D', b'R']);
        pic.extend_from_slice(&480u32.to_be_bytes());
        pic.extend_from_slice(&320u32.to_be_bytes());
        let geom_calls = std::cell::Cell::new(0);
        let payload = enc
            .encode_request(std::slice::from_ref(&pic), || {
                geom_calls.set(geom_calls.get() + 1);
                Ok((32, 8, 4096))
            })
            .unwrap();
        assert_eq!(payload.combine.as_path(), std::path::Path::new("@raw"));
        assert_eq!(payload.pictures[0].n, 150);
        assert_eq!(payload.lens, vec![pic.len() as u64]);
        assert_eq!(payload.raw_frame.as_deref(), Some(pic.as_slice()));
        assert_eq!(payload.px.as_deref(), Some("480x320"));
        // second request: the geometry was asked once (kept), and the frame is rebuilt anyway -
        // the tower re-encodes, this server only caches the grid
        let again = enc
            .encode_request(&[pic.clone(), pic.clone()], || {
                geom_calls.set(geom_calls.get() + 1);
                Ok((32, 8, 4096))
            })
            .unwrap();
        assert_eq!(geom_calls.get(), 1);
        let key = picture_key(&pic);
        assert_eq!(payload.img_keys, key);
        assert_eq!(again.img_keys, format!("{key},{key}")); // two pictures, one cached grid
        assert_eq!(again.lens, vec![pic.len() as u64; 2]);
        assert_eq!(again.raw_frame.as_deref().unwrap().len(), 2 * pic.len());
        drop(enc);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
