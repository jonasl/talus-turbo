//! Unified request parser for `GEN`, `GENI`, `BGEN`, `BGENI`, and `BPREFILL`.
//!
//! Replaces the duplicated slot-header and key=value parsers across
//! `qwen4exp/cli.rs`, `gemma4/serve.rs`, `nemochonk/serve.rs`, and
//! `inkling2/serve.rs`.

use std::io::Write;

use crate::batch::{parse_slot_command, SlotCommand};
use crate::telemetry::{write_bp_err_line, write_slot_err_line};
use crate::{gen_value_decode, parse_ids_str, GenCommand};

/// Leading command verb for a generation or prefill request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotRequestKind {
    Gen,
    GenI,
    BGen,
    BGenI,
    BPrefill,
}

impl SlotRequestKind {
    #[inline]
    pub const fn verb(self) -> &'static str {
        match self {
            Self::Gen => "GEN",
            Self::GenI => "GENI",
            Self::BGen => "BGEN",
            Self::BGenI => "BGENI",
            Self::BPrefill => "BPREFILL",
        }
    }

    #[inline]
    pub const fn is_batch(self) -> bool {
        matches!(self, Self::BGen | Self::BGenI | Self::BPrefill)
    }

    #[inline]
    pub const fn is_bprefill(self) -> bool {
        matches!(self, Self::BPrefill)
    }

    #[inline]
    pub const fn is_img_verb(self) -> bool {
        matches!(self, Self::GenI | Self::BGenI)
    }
}

/// Unified parsed request for all five stdio generation/prefill verbs.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotRequest {
    pub kind: SlotRequestKind,
    /// Slot index for `BGEN`, `BGENI`, and `BPREFILL`; `None` for solo `GEN`/`GENI`.
    pub slot: Option<usize>,
    /// Canonical sampling parameters, flags, and prompt token IDs.
    pub gen: GenCommand,
    /// Optional per-request `decode_share=` override.
    pub decode_share: Option<f64>,
    /// Optional thinking token budget (`max_thinking_tokens=`, used by Gemma4).
    pub max_thinking_tokens: Option<i64>,
    /// Optional `short_read=` token threshold (used by Qwen4).
    pub short_read: Option<i64>,
    /// Optional `pcie_frac=` override (clamped to `0.0..=1.0`, used by Qwen4).
    pub pcie_frac: Option<f64>,
    /// Optional `aux_cpus=` flag (`0` or `1`, used by Qwen4).
    pub aux_cpus: Option<i32>,
    /// Optional `cvec=` control-vector flag (used by Qwen4).
    pub cvec: Option<i32>,
    /// Optional `ckpt=` checkpoint flag (`0` or `1`, used by Qwen4).
    pub ckpt: Option<i32>,
    /// Optional `pin=` pin duration/count (used by Qwen4).
    pub pin: Option<i64>,
    /// Vision embedding path, `"@px"`, or `"@raw"` when present.
    pub emb_path: Option<String>,
    /// True when `emb_path` is `"@raw"`.
    pub is_raw: bool,
    /// True when `emb_path` is `"@px"` or `"@raw"`.
    pub is_pixels: bool,
    /// Raw `img_keys=` value (comma-separated hex keys).
    pub img_keys: Option<String>,
    /// Raw `img_px=` value (`<w>x<h>,...`).
    pub img_px: Option<String>,
    /// Raw `img_bytes=` value (comma-separated byte counts).
    pub img_bytes: Option<String>,
    /// Raw `vid_keys=` value.
    pub vid_keys: Option<String>,
    /// Optional `vid_frames=` count.
    pub vid_frames: Option<i64>,
    /// Optional `vid_pad=` count.
    pub vid_pad: Option<i64>,
    /// True if any key=value flag `seed=` was explicitly present on the wire.
    pub has_seed: bool,
    /// True if `top_k=` was explicitly present on the wire.
    pub has_top_k: bool,
    /// True if `penalty_last_n=` was explicitly present on the wire.
    pub has_penalty_last_n: bool,
    /// True if `spec_min_p=` was explicitly present on the wire.
    pub has_spec_min_p: bool,
}

impl SlotRequest {
    #[inline]
    pub const fn is_batch(&self) -> bool {
        self.kind.is_batch()
    }

    #[inline]
    pub const fn is_bprefill(&self) -> bool {
        self.kind.is_bprefill()
    }

    /// True if this request uses an image/video verb, embedding path, or frame keys.
    #[inline]
    pub fn is_vision(&self) -> bool {
        self.kind.is_img_verb()
            || self.emb_path.is_some()
            || self.img_keys.is_some()
            || self.img_bytes.is_some()
            || self.img_px.is_some()
            || self.vid_keys.is_some()
    }

    /// Parses `img_keys=` as hex `u64` keys matching `generate.cpp`.
    /// Empty entries or malformed characters clear the entire list.
    pub fn parse_img_keys_hex(&self) -> Vec<u64> {
        let Some(v) = self.img_keys.as_deref() else {
            return Vec::new();
        };
        parse_img_keys_hex(v)
    }

    /// Returns the raw `img_keys=` entries split by comma (skipping empties).
    pub fn img_key_list(&self) -> Vec<String> {
        crate::framing::parse_img_key_list(self.img_keys.as_deref())
    }
}

/// Structured parse or validation error carrying the wire error channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotRequestError {
    pub slot: Option<usize>,
    pub is_bprefill: bool,
    pub message: String,
}

impl SlotRequestError {
    pub fn new(slot: Option<usize>, is_bprefill: bool, message: impl Into<String>) -> Self {
        Self {
            slot,
            is_bprefill,
            message: message.into(),
        }
    }

    /// Formats the wire error line (`BPERR <slot> <msg>` for slot-scoped
    /// `BPREFILL` failures, `ERR <msg>` for control-line admission failures).
    pub fn to_wire_line(&self) -> String {
        match self.slot {
            Some(s) if self.is_bprefill => format!("BPERR {s} {}", self.message),
            _ => format!("ERR {}", self.message),
        }
    }

    /// Emits this error on the appropriate wire channel and flushes `out`.
    pub fn emit(&self, out: &mut (impl Write + ?Sized)) -> std::io::Result<()> {
        match self.slot {
            Some(s) if self.is_bprefill => write_bp_err_line(out, s, &self.message),
            _ => write_slot_err_line(out, self.slot.unwrap_or(0), false, &self.message),
        }
    }
}

impl std::fmt::Display for SlotRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_wire_line())
    }
}

impl std::error::Error for SlotRequestError {}

/// Parses `img_keys=<hex>,<hex>,...` matching `generate.cpp`: base-16 per
/// entry; an empty entry or stray character clears the entire list.
pub fn parse_img_keys_hex(v: &str) -> Vec<u64> {
    let b = v.as_bytes();
    let mut out = Vec::new();
    let mut q = 0usize;
    while q < b.len() {
        let mut k = q;
        if k + 1 < b.len()
            && b[k] == b'0'
            && (b[k + 1] | 0x20) == b'x'
            && k + 2 < b.len()
            && b[k + 2].is_ascii_hexdigit()
        {
            k += 2;
        }
        let d0 = k;
        while k < b.len() && b[k].is_ascii_hexdigit() {
            k += 1;
        }
        if k == d0 {
            out.clear();
            break;
        }
        let mut val: u64 = 0;
        let mut overflow = false;
        for &c in &b[d0..k] {
            let dig = match c {
                b'0'..=b'9' => (c - b'0') as u64,
                b'a'..=b'f' => (c - b'a' + 10) as u64,
                b'A'..=b'F' => (c - b'A' + 10) as u64,
                _ => unreachable!(),
            };
            match val.checked_mul(16).and_then(|x| x.checked_add(dig)) {
                Some(nv) => val = nv,
                None => overflow = true,
            }
        }
        out.push(if overflow { u64::MAX } else { val });
        if k == b.len() {
            break;
        }
        if b[k] != b',' {
            out.clear();
            break;
        }
        q = k + 1;
    }
    out
}

fn parse_bool_flag(v: &str) -> bool {
    v.eq_ignore_ascii_case("true") || v.trim().parse::<i64>().unwrap_or(0) != 0
}

fn looks_like_ids(tok: &str) -> bool {
    !tok.is_empty()
        && tok
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b',' | b'-' | b'+'))
}

/// Parses a trimmed stdio line (`GEN`/`GENI`/`BGEN`/`BGENI`/`BPREFILL`) into a
/// unified [`SlotRequest`].
pub fn parse_slot_request_line(line: &str) -> Result<SlotRequest, SlotRequestError> {
    let cmd = parse_slot_command(line);
    parse_slot_request(&cmd)
}

/// Parses a [`SlotCommand`] (`Gen`, `BGen`, or `BPrefill`) into a unified
/// [`SlotRequest`].
pub fn parse_slot_request(cmd: &SlotCommand<'_>) -> Result<SlotRequest, SlotRequestError> {
    let (kind, rest) = match *cmd {
        SlotCommand::Gen {
            is_img: false,
            rest,
        } => (SlotRequestKind::Gen, rest),
        SlotCommand::Gen { is_img: true, rest } => (SlotRequestKind::GenI, rest),
        SlotCommand::BGen {
            is_img: false,
            rest,
        } => (SlotRequestKind::BGen, rest),
        SlotCommand::BGen { is_img: true, rest } => (SlotRequestKind::BGenI, rest),
        SlotCommand::BPrefill(rest) => (SlotRequestKind::BPrefill, rest),
        _ => {
            return Err(SlotRequestError::new(
                None,
                false,
                "expected GEN, GENI, BGEN, BGENI, or BPREFILL",
            ));
        }
    };

    let verb = kind.verb();
    let is_bp = kind.is_bprefill();
    let mut cursor = rest.trim_start();

    let slot = if kind.is_batch() {
        let Some((slot_tok, after)) = cursor.split_once(char::is_whitespace) else {
            return Err(SlotRequestError::new(
                None,
                is_bp,
                format!("{verb}: missing slot"),
            ));
        };
        let parsed_slot = slot_tok.parse::<usize>().map_err(|_| {
            SlotRequestError::new(None, is_bp, format!("{verb}: invalid slot {slot_tok}"))
        })?;
        cursor = after.trim_start();
        Some(parsed_slot)
    } else {
        None
    };

    let Some((max_new_tok, after_max)) = cursor.split_once(char::is_whitespace) else {
        return Err(SlotRequestError::new(
            slot,
            is_bp,
            format!("{verb}: invalid max_new"),
        ));
    };
    let max_new = max_new_tok
        .parse::<i64>()
        .map_err(|_| SlotRequestError::new(slot, is_bp, format!("{verb}: invalid max_new")))?;
    if max_new < 0 {
        return Err(SlotRequestError::new(
            slot,
            is_bp,
            format!("{verb}: invalid max_new"),
        ));
    }

    let mut req = SlotRequest {
        kind,
        slot,
        gen: GenCommand {
            max_new,
            ..GenCommand::default()
        },
        decode_share: None,
        max_thinking_tokens: None,
        short_read: None,
        pcie_frac: None,
        aux_cpus: None,
        cvec: None,
        ckpt: None,
        pin: None,
        emb_path: None,
        is_raw: false,
        is_pixels: false,
        img_keys: None,
        img_px: None,
        img_bytes: None,
        vid_keys: None,
        vid_frames: None,
        vid_pad: None,
        has_seed: false,
        has_top_k: false,
        has_penalty_last_n: false,
        has_spec_min_p: false,
    };

    cursor = after_max.trim_start();
    while !cursor.is_empty() {
        let tok_end = cursor.find(char::is_whitespace).unwrap_or(cursor.len());
        let tok = &cursor[..tok_end];
        let Some((key, val)) = tok.split_once('=') else {
            break;
        };
        if key.is_empty() {
            break;
        }
        let fv = val.parse::<f32>().unwrap_or(0.0);
        let iv = val.parse::<i32>().unwrap_or(0);
        match key {
            "temperature" => req.gen.temperature = fv,
            "top_p" => req.gen.top_p = fv,
            "top_k" => {
                req.gen.top_k = iv;
                req.has_top_k = true;
            }
            "min_p" => req.gen.min_p = fv,
            "penalty_last_n" => {
                req.gen.penalty_last_n = iv;
                req.has_penalty_last_n = true;
            }
            "penalty_repeat" => req.gen.penalty_repeat = fv,
            "penalty_freq" => req.gen.penalty_freq = fv,
            "penalty_present" => req.gen.penalty_present = fv,
            "seed" => {
                req.gen.seed = val.parse::<u64>().unwrap_or(0);
                req.has_seed = true;
            }
            "ignore_eos" => req.gen.ignore_eos = parse_bool_flag(val),
            "cache" => req.gen.use_cache = parse_bool_flag(val),
            "logprobs" => {
                req.gen.logprobs =
                    Some(iv.clamp(0, talus_spec::logprobs::MAX_TOP_K as i32) as usize);
            }
            "json_schema" => req.gen.json_schema = Some(gen_value_decode(val)),
            "logit_bias" => req.gen.logit_bias = Some(gen_value_decode(val)),
            "spec_min_p" => {
                let clamped = fv.clamp(0.0, 1.0);
                req.gen.spec_min_p = Some(clamped);
                req.has_spec_min_p = true;
            }
            "decode_share" => {
                if let Ok(dv) = val.parse::<f64>() {
                    if dv.is_finite() {
                        req.decode_share = Some(dv.clamp(0.0, 1.0));
                    }
                }
            }
            "max_thinking_tokens" => {
                req.max_thinking_tokens = Some(val.parse::<i64>().unwrap_or(-1));
            }
            "short_read" => req.short_read = Some(val.parse::<i64>().unwrap_or(0).max(0)),
            "pcie_frac" => {
                if let Ok(dv) = val.parse::<f64>() {
                    if dv.is_finite() {
                        req.pcie_frac = Some(dv.clamp(0.0, 1.0));
                    }
                }
            }
            "aux_cpus" => req.aux_cpus = Some(i32::from(iv != 0)),
            "cvec" => req.cvec = Some(iv),
            "ckpt" => req.ckpt = Some(i32::from(iv != 0)),
            "pin" => req.pin = Some(val.parse::<i64>().unwrap_or(0).max(0)),
            "img_keys" => req.img_keys = Some(val.to_string()),
            "img_px" => req.img_px = Some(val.to_string()),
            "img_bytes" => req.img_bytes = Some(val.to_string()),
            "vid_keys" => req.vid_keys = Some(val.to_string()),
            "vid_frames" => req.vid_frames = Some(val.parse::<i64>().unwrap_or(0)),
            "vid_pad" => req.vid_pad = Some(val.parse::<i64>().unwrap_or(0)),
            _ => {}
        }
        cursor = cursor[tok_end..].trim_start();
    }

    // Optional `@raw`, `@px`, or embedding-file path before the token IDs.
    if let Some((first_tok, after_tok)) = cursor.split_once(char::is_whitespace) {
        if first_tok == "@raw" || first_tok == "@px" || !looks_like_ids(first_tok) {
            req.is_pixels = matches!(first_tok, "@px" | "@raw");
            req.is_raw = first_tok == "@raw";
            req.emb_path = Some(first_tok.to_string());
            cursor = after_tok.trim_start();
        }
    } else if kind.is_img_verb() && !cursor.is_empty() && !looks_like_ids(cursor) {
        return Err(SlotRequestError::new(
            slot,
            is_bp,
            format!("{verb}: missing token list"),
        ));
    }

    let ids_str = cursor.trim();
    if ids_str.is_empty() {
        return Err(SlotRequestError::new(
            slot,
            is_bp,
            "bad request: empty token list",
        ));
    }
    let prompt_ids = parse_ids_str(ids_str);
    if prompt_ids.is_empty() {
        return Err(SlotRequestError::new(
            slot,
            is_bp,
            "bad request: empty token list",
        ));
    }
    req.gen.prompt_ids = prompt_ids;
    Ok(req)
}

/// Parses and validates a [`SlotCommand`] against slot count, vision support,
/// and whether `max_new == 0` is permitted.
pub fn parse_slot_request_checked(
    cmd: &SlotCommand<'_>,
    n_slots: usize,
    vision_enabled: bool,
    require_positive_max_new: bool,
) -> Result<SlotRequest, SlotRequestError> {
    let req = parse_slot_request(cmd)?;
    if let Some(slot) = req.slot {
        if slot >= n_slots {
            return Err(SlotRequestError::new(
                Some(slot),
                req.is_bprefill(),
                format!("slot {slot} out of range"),
            ));
        }
    }
    if require_positive_max_new && req.gen.max_new < 1 {
        return Err(SlotRequestError::new(
            req.slot,
            req.is_bprefill(),
            format!("{}: invalid max_new", req.kind.verb()),
        ));
    }
    if req.is_vision() && !vision_enabled {
        return Err(SlotRequestError::new(
            req.slot,
            req.is_bprefill(),
            "this engine was started without --vision",
        ));
    }
    Ok(req)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_five_verbs_and_flags() {
        let g = parse_slot_request_line(
            "GEN 64 temperature=0.7 top_p=0.9 top_k=40 min_p=0.05 seed=42 ignore_eos=1 cache=0 max_thinking_tokens=128 1,2,3",
        )
        .unwrap();
        assert_eq!(g.kind, SlotRequestKind::Gen);
        assert_eq!(g.slot, None);
        assert_eq!(g.gen.max_new, 64);
        assert!((g.gen.temperature - 0.7).abs() < 1e-6);
        assert_eq!(g.gen.top_k, 40);
        assert_eq!(g.gen.seed, 42);
        assert!(g.gen.ignore_eos);
        assert!(!g.gen.use_cache);
        assert_eq!(g.max_thinking_tokens, Some(128));
        assert_eq!(g.gen.prompt_ids, vec![1, 2, 3]);
        assert!(!g.is_vision());

        let bp = parse_slot_request_line(
            "BPREFILL 2 32 cache=1 decode_share=0.25 short_read=128 img_keys=ab,cd img_bytes=10,20 @raw 10,20,30",
        )
        .unwrap();
        assert_eq!(bp.kind, SlotRequestKind::BPrefill);
        assert_eq!(bp.slot, Some(2));
        assert_eq!(bp.gen.max_new, 32);
        assert_eq!(bp.decode_share, Some(0.25));
        assert_eq!(bp.short_read, Some(128));
        assert!(bp.is_raw);
        assert!(bp.is_pixels);
        assert!(bp.is_vision());
        assert_eq!(bp.parse_img_keys_hex(), vec![0xab, 0xcd]);
        assert_eq!(bp.img_key_list(), vec!["ab", "cd"]);
        assert_eq!(bp.gen.prompt_ids, vec![10, 20, 30]);

        let bg = parse_slot_request_line("BGENI 1 16 img_px=4x2 @px 5,6").unwrap();
        assert_eq!(bg.kind, SlotRequestKind::BGenI);
        assert_eq!(bg.slot, Some(1));
        assert!(bg.is_pixels);
        assert!(!bg.is_raw);
        assert_eq!(bg.gen.prompt_ids, vec![5, 6]);

        let sve = parse_slot_request_line("GENI 8 /tmp/a.sve 7,8,9").unwrap();
        assert_eq!(sve.kind, SlotRequestKind::GenI);
        assert_eq!(sve.emb_path.as_deref(), Some("/tmp/a.sve"));
        assert!(!sve.is_pixels);
        assert_eq!(sve.gen.prompt_ids, vec![7, 8, 9]);
    }

    #[test]
    fn validates_errors_and_wire_channels() {
        let missing_slot = parse_slot_request_line("BPREFILL").unwrap_err();
        assert_eq!(missing_slot.to_wire_line(), "ERR BPREFILL: missing slot");

        let bad_slot = parse_slot_request_line("BPREFILL abc 10 1,2").unwrap_err();
        assert_eq!(bad_slot.to_wire_line(), "ERR BPREFILL: invalid slot abc");

        let bad_max = parse_slot_request_line("BPREFILL 2 nope 1,2").unwrap_err();
        assert_eq!(bad_max.to_wire_line(), "BPERR 2 BPREFILL: invalid max_new");

        let oor =
            parse_slot_request_checked(&parse_slot_command("BPREFILL 4 16 1,2"), 4, true, true)
                .unwrap_err();
        assert_eq!(oor.to_wire_line(), "BPERR 4 slot 4 out of range");

        let no_vis = parse_slot_request_checked(
            &parse_slot_command("BGENI 1 8 img_keys=a @raw 1,2"),
            4,
            false,
            true,
        )
        .unwrap_err();
        assert_eq!(
            no_vis.to_wire_line(),
            "ERR this engine was started without --vision"
        );

        let zero_max =
            parse_slot_request_checked(&parse_slot_command("BPREFILL 1 0 1,2"), 4, true, true)
                .unwrap_err();
        assert_eq!(zero_max.to_wire_line(), "BPERR 1 BPREFILL: invalid max_new");

        // img_keys edge cases
        assert_eq!(parse_img_keys_hex("0x1a,ff,"), vec![0x1a, 0xff]);
        assert!(parse_img_keys_hex("1a,,ff").is_empty());
        assert!(parse_img_keys_hex("1a,zz").is_empty());
    }
}
