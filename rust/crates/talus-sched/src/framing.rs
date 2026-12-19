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
}
