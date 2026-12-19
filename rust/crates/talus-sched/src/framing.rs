//! Binary wire-framing helpers for the stdio engine protocol (`GENI` / `BGENI` / `BPREFILL`).
//!
//! Moved out of `talus-model::qwen4exp::vision` so all engines share one protocol framer
//! without cross-importing from a model-specific module.

use std::io::Read;

/// Maximum binary frame length accepted on stdin (12 MiB).
pub const MAX_FRAME_BYTES: usize = 12 << 20;

/// Parsed `img_px=<w>x<h>,...` pixel dimensions and total RGB byte length.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PixelSpec {
    pub sizes: Vec<(u32, u32)>,
    /// `sum(w * h * 3)`, the exact byte length of the following raw RGB frame.
    pub bytes: usize,
}

/// Parses `img_px` (`<w>x<h>` entries joined by `,`, decimal `1..=65535`). `None` if malformed.
pub fn parse_img_px(v: &str) -> Option<PixelSpec> {
    let mut sizes = Vec::new();
    let mut bytes = 0usize;
    for e in v.split(',') {
        let (w, h) = e.split_once('x')?;
        if w.is_empty()
            || h.is_empty()
            || !w.bytes().all(|b| b.is_ascii_digit())
            || !h.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let (w, h): (u32, u32) = (w.parse().ok()?, h.parse().ok()?);
        if w == 0 || h == 0 || w > 65535 || h > 65535 {
            return None;
        }
        bytes = bytes.checked_add((w as usize).checked_mul(h as usize)?.checked_mul(3)?)?;
        sizes.push((w, h));
    }
    (!sizes.is_empty()).then_some(PixelSpec { sizes, bytes })
}

/// Parses `img_bytes` (the `@raw` form): exact per-picture byte lengths, decimal, non-empty,
/// each capped at [`MAX_FRAME_BYTES`]. `None` if malformed.
pub fn parse_img_bytes(v: &str) -> Option<Vec<u64>> {
    let mut lens = Vec::new();
    for e in v.split(',') {
        if e.is_empty() || !e.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let n: u64 = e.parse().ok()?;
        if n == 0 || n > MAX_FRAME_BYTES as u64 {
            return None;
        }
        lens.push(n);
    }
    (!lens.is_empty()).then_some(lens)
}

/// Returns the number of raw binary frame bytes immediately following `line` on stdin.
///
/// Only `GENI`, `BGENI`, and `BPREFILL` lines in `@px` (with `img_px=`) or `@raw` (with
/// `img_bytes=`) form carry a frame. Malformed size lists return `None`.
pub fn frame_len(line: &str) -> Option<usize> {
    if !line.starts_with("GENI ") && !line.starts_with("BGENI ") && !line.starts_with("BPREFILL ") {
        return None;
    }
    let mut px = None;
    let mut by = None;
    let mut at_px = false;
    let mut at_raw = false;
    for tok in line.split(' ') {
        if let Some(v) = tok.strip_prefix("img_px=") {
            px = Some(v);
        } else if let Some(v) = tok.strip_prefix("img_bytes=") {
            by = Some(v);
        } else if tok == "@px" {
            at_px = true;
            break;
        } else if tok == "@raw" {
            at_raw = true;
            break;
        } else if !tok.contains('=')
            && tok != "GENI"
            && tok != "BGENI"
            && tok != "BPREFILL"
            && !tok.bytes().all(|b| b.is_ascii_digit())
        {
            break; // SVE path: no frame
        }
    }
    if at_raw {
        return by
            .and_then(parse_img_bytes)
            .map(|l| l.iter().sum::<u64>() as usize);
    }
    if !at_px {
        return None;
    }
    px.and_then(parse_img_px).map(|s| s.bytes)
}

/// Reads the binary frame following `line` from `r`.
///
/// - `Ok(None)`: `line` carries no binary frame.
/// - `Ok(Some(v))`: frame bytes read (`Vec::new()` if over [`MAX_FRAME_BYTES`], bytes discarded).
/// - `Err(())`: EOF or I/O error before the frame finished.
#[allow(clippy::result_unit_err)]
pub fn read_frame(line: &str, r: &mut impl Read) -> Result<Option<Vec<u8>>, ()> {
    let Some(len) = frame_len(line) else {
        return Ok(None);
    };
    if len <= MAX_FRAME_BYTES {
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf).map_err(|_| ())?;
        Ok(Some(buf))
    } else {
        let n = std::io::copy(&mut Read::take(&mut *r, len as u64), &mut std::io::sink())
            .map_err(|_| ())?;
        if n == len as u64 {
            Ok(Some(Vec::new()))
        } else {
            Err(())
        }
    }
}

/// Parsed vision/scheduling metadata stripped from a `GENI`/`BGENI`/`BPREFILL` command tail.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisionLineMeta {
    pub gen_line: String,
    pub img_keys: Option<String>,
    pub img_bytes: Option<String>,
    pub decode_share: Option<f64>,
}

/// Strips `GENI`/`BGENI`/`BPREFILL` vision and scheduling tokens
/// (`img_keys=`, `img_bytes=`, `img_px=`, `vid_*=`, `decode_share=`, `@raw`)
/// so `parse_gen_line` parses sampling keys & prompt CSV uniformly across engines.
pub fn strip_vision_tokens(tokens: &[&str]) -> VisionLineMeta {
    let mut img_keys: Option<String> = None;
    let mut img_bytes: Option<String> = None;
    let mut decode_share: Option<f64> = None;
    let mut kept: Vec<&str> = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        if tok == "@raw" {
            continue;
        }
        if let Some((k, v)) = tok.split_once('=') {
            match k {
                "img_keys" => {
                    img_keys = Some(v.to_string());
                    continue;
                }
                "img_bytes" => {
                    img_bytes = Some(v.to_string());
                    continue;
                }
                "decode_share" => {
                    if let Ok(fv) = v.parse::<f64>() {
                        if fv.is_finite() {
                            decode_share = Some(fv.clamp(0.0, 1.0));
                        }
                    }
                    continue;
                }
                "img_px" | "vid_keys" | "vid_frames" | "vid_pad" => {
                    continue;
                }
                _ => {}
            }
        }
        kept.push(tok);
    }
    VisionLineMeta {
        gen_line: format!("GEN {}", kept.join(" ")),
        img_keys,
        img_bytes,
        decode_share,
    }
}

/// Splits an optional comma-separated `img_keys` string into non-empty owned keys.
pub fn parse_img_key_list(img_keys: Option<&str>) -> Vec<String> {
    img_keys
        .map(|s| {
            s.split(',')
                .filter(|k| !k.is_empty())
                .map(|k| k.to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// Validates and slices a `@raw` multi-picture frame into `(key, bytes)` pairs.
pub fn slice_raw_vision_frame<'a>(
    img_keys: Option<&'a str>,
    img_bytes: Option<&str>,
    frame: Option<&'a [u8]>,
) -> Result<Vec<(&'a str, &'a [u8])>, String> {
    let keys_str = img_keys.ok_or_else(|| "GENI/BGENI missing img_keys".to_string())?;
    let bytes_str = img_bytes.ok_or_else(|| "GENI/BGENI missing img_bytes".to_string())?;
    let raw = frame.ok_or_else(|| "GENI/BGENI missing @raw binary frame".to_string())?;

    let keys: Vec<&str> = keys_str.split(',').filter(|s| !s.is_empty()).collect();
    let lens: Vec<usize> = bytes_str
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| format!("bad img_bytes {s}")))
        .collect::<Result<Vec<_>, _>>()?;
    if keys.len() != lens.len() || keys.is_empty() {
        return Err("GENI/BGENI img_keys / img_bytes length mismatch".to_string());
    }
    let total_len: usize = lens.iter().sum();
    if total_len != raw.len() {
        return Err(format!(
            "GENI/BGENI frame len {} != sum(img_bytes) {total_len}",
            raw.len()
        ));
    }

    let mut out = Vec::with_capacity(keys.len());
    let mut off = 0usize;
    for (key, len) in keys.into_iter().zip(lens) {
        out.push((key, &raw[off..off + len]));
        off += len;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn frame_len_and_read_frame_roundtrip() {
        let line = "BPREFILL 0 48 img_keys=ab,cd img_bytes=4,3 @raw 1,2";
        assert_eq!(frame_len(line), Some(7));
        let mut r = Cursor::new(b"STOPxyz\n".as_slice());
        assert_eq!(read_frame(line, &mut r), Ok(Some(b"STOPxyz".to_vec())));

        let mut short = Cursor::new(b"ab".as_slice());
        assert!(read_frame("GENI 8 img_px=2x2 @px 1", &mut short).is_err());
        assert_eq!(read_frame("GEN 8 1,2,3", &mut Cursor::new(b"")), Ok(None));
    }

    #[test]
    fn strip_and_slice_raw_vision_frame() {
        let toks = [
            "48",
            "img_keys=k1,k2",
            "img_bytes=3,2",
            "decode_share=0.5",
            "img_px=2x2",
            "@raw",
            "1,2,3",
        ];
        let meta = strip_vision_tokens(&toks);
        assert_eq!(meta.gen_line, "GEN 48 1,2,3");
        assert_eq!(meta.img_keys.as_deref(), Some("k1,k2"));
        assert_eq!(meta.img_bytes.as_deref(), Some("3,2"));
        assert_eq!(meta.decode_share, Some(0.5));
        assert_eq!(
            parse_img_key_list(meta.img_keys.as_deref()),
            vec!["k1".to_string(), "k2".to_string()]
        );

        let slices = slice_raw_vision_frame(
            meta.img_keys.as_deref(),
            meta.img_bytes.as_deref(),
            Some(b"abcde"),
        )
        .expect("slice ok");
        assert_eq!(
            slices,
            vec![("k1", b"abc".as_slice()), ("k2", b"de".as_slice())]
        );
        assert!(slice_raw_vision_frame(
            meta.img_keys.as_deref(),
            meta.img_bytes.as_deref(),
            Some(b"abcd")
        )
        .is_err());
    }
}
