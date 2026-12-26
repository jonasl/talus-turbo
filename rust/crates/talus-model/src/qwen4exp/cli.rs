//! CLI / GGUF inspection and `--serve` protocol line validator for Flash-Next (`qwen4exp`).

use std::path::Path;

pub const ARCH_NAME: &str = "qwen4exp";

/// Checks whether a GGUF file at `path` has `general.architecture == "qwen4exp"`.
pub fn is_qwen4exp_model(path: &Path) -> bool {
    if let Ok(gguf) = talus_gguf::GgufFile::open(path) {
        if gguf.get_str("general.architecture") == Some(ARCH_NAME) {
            return true;
        }
    }
    if let Ok(model) = talus_gguf::GgufModel::open(path) {
        if model.meta_shard().get_str("general.architecture") == Some(ARCH_NAME) {
            return true;
        }
    }
    false
}

/// Checks whether the argument list invokes a Flash-Next pack (`--pack <DIR>`).
pub fn has_pack_flag<S: AsRef<str>>(argv: &[S]) -> bool {
    argv.iter().any(|a| a.as_ref() == "--pack")
}

/// Checks whether the argument list invokes `--fn-dump-compare <lhs_dir> <rhs_dir>`.
pub fn parse_fn_dump_compare_args<S: AsRef<str>>(argv: &[S]) -> Option<(String, String)> {
    let mut i = 1usize;
    while i + 2 < argv.len() {
        if argv[i].as_ref() == "--fn-dump-compare" {
            return Some((
                argv[i + 1].as_ref().to_string(),
                argv[i + 2].as_ref().to_string(),
            ));
        }
        i += 1;
    }
    None
}

/// Checks whether the argument list passes `--model` / `--native` / `-m` pointing to a `qwen4exp` GGUF,
/// or passes `--pack` or `--fn-dump-compare`.
pub fn is_qwen4exp_invocation<S: AsRef<str>>(argv: &[S]) -> bool {
    if has_pack_flag(argv) || parse_fn_dump_compare_args(argv).is_some() {
        return true;
    }
    let mut i = 1usize;
    while i + 1 < argv.len() {
        let flag = argv[i].as_ref();
        if flag == "--model" || flag == "--native" || flag == "-m" {
            let path = Path::new(argv[i + 1].as_ref());
            if is_qwen4exp_model(path) {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Parses a comma-separated list of `i64` token IDs (`parse_i64_list` in `generate.cpp`).
pub fn parse_i64_list(s: &str) -> Result<Vec<i64>, String> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in s.split(',') {
        if part.is_empty() {
            continue;
        }
        let val = part
            .trim_start()
            .parse::<i64>()
            .map_err(|_| "invalid token id: expected an integer in [0, 2147483647]".to_string())?; // generate.cpp's text (talus#92)
        out.push(val);
    }
    Ok(out)
}

/// Parsed `GEN <max_new> [key=val ...] <id,id,...>` request on the `--serve` line protocol.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedServeGenRequest {
    pub max_new: i64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub penalty_last_n: i32,
    pub penalty_repeat: f32,
    pub penalty_freq: f32,
    pub penalty_present: f32,
    pub seed: u64,
    pub pcie_frac: f64,
    pub spec_min_p: f64,
    pub aux_cpus: i32,
    pub req_cvec: i32,
    pub req_ckpt: i32,
    pub req_pin: i64,
    pub req_ignore_eos: bool,
    pub req_cache: bool,
    pub bias_text: Option<String>,
    /// Optional compact JSON Schema for grammar-constrained decoding (`json_schema=`, %-decoded).
    pub json_schema: Option<String>,
    pub ids: Vec<i64>,
    /// S12-v: a `GENI` line (pictures); `emb_path` = its SVE1 embeddings file (the first token without `=`).
    pub geni: bool,
    pub emb_path: String,
    /// `img_keys=<hex>,...` (#2228), cleared when malformed, as generate.cpp
    pub img_keys: Vec<u64>,
    /// D3b-2: the pixel form (`@px` where the SVE path stands) and its raw `img_px=` value
    pub pixels: bool,
    pub img_px: Option<String>,
    /// Raw form (`@raw`): the tower decodes the frame itself; `img_bytes` is its exact
    /// per-picture framing, `img_px` (optional here) the server's size prediction
    pub raw: bool,
    pub img_bytes: Option<String>,
    /// video (docs/VIDEO.md, V3): the video's content hash key (`vid_keys=`), its
    /// frame count (`vid_frames=`), and the `<|video_pad|>` token id the spliced
    /// prompt carries (`vid_pad=`).  `None` = no video.  The video's frames ride
    /// the same `@raw`/`img_bytes` path as pictures.
    pub vid_keys: Option<String>,
    pub vid_frames: Option<i64>,
    pub vid_pad: Option<i64>,
}

/// Converts a unified [`talus_sched::SlotRequest`] into qwen4exp's typed request struct.
pub fn serve_req_from_slot_request(
    req: &talus_sched::SlotRequest,
    default_pcie_frac: f64,
    default_spec_min_p: f64,
) -> ParsedServeGenRequest {
    ParsedServeGenRequest {
        max_new: req.gen.max_new,
        temperature: req.gen.temperature,
        top_p: req.gen.top_p,
        top_k: if req.has_top_k { req.gen.top_k } else { 20 },
        min_p: req.gen.min_p,
        penalty_last_n: if req.has_penalty_last_n {
            req.gen.penalty_last_n
        } else {
            0
        },
        penalty_repeat: req.gen.penalty_repeat,
        penalty_freq: req.gen.penalty_freq,
        penalty_present: req.gen.penalty_present,
        seed: if req.has_seed { req.gen.seed } else { 0 },
        pcie_frac: req.pcie_frac.unwrap_or(default_pcie_frac),
        spec_min_p: req
            .gen
            .spec_min_p
            .map(|v| v as f64)
            .unwrap_or(default_spec_min_p),
        aux_cpus: req.aux_cpus.unwrap_or(-1),
        req_cvec: req.cvec.unwrap_or(1),
        req_ckpt: req.ckpt.unwrap_or(1),
        req_pin: req.pin.unwrap_or(0),
        req_ignore_eos: req.gen.ignore_eos,
        req_cache: req.gen.use_cache,
        bias_text: req.gen.logit_bias.clone(),
        json_schema: req.gen.json_schema.clone(),
        ids: req.gen.prompt_ids.iter().map(|&x| x as i64).collect(),
        geni: req.kind.is_img_verb() || req.emb_path.is_some(),
        emb_path: req.emb_path.clone().unwrap_or_default(),
        img_keys: req.parse_img_keys_hex(),
        pixels: req.is_pixels,
        img_px: req.img_px.clone(),
        raw: req.is_raw,
        img_bytes: req.img_bytes.clone(),
        vid_keys: req.vid_keys.clone(),
        vid_frames: req.vid_frames,
        vid_pad: req.vid_pad,
    }
}

/// Parses a `GEN <max_new> [key=val ...] <id,id,...>` protocol line via `talus_sched`.
pub fn parse_serve_gen_line(
    line: &str,
    default_pcie_frac: f64,
    default_spec_min_p: f64,
) -> Result<ParsedServeGenRequest, String> {
    parse_serve_gen_line_v(line, default_pcie_frac, default_spec_min_p, false)
}

/// Thin wrapper over [`talus_sched::parse_slot_request_line`] preserving legacy
/// `generate.cpp` error texts for `qwen4exp` callers and tests.
pub fn parse_serve_gen_line_v(
    line: &str,
    default_pcie_frac: f64,
    default_spec_min_p: f64,
    vision: bool,
) -> Result<ParsedServeGenRequest, String> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let geni = trimmed.starts_with("GENI ");
    if geni && !vision {
        return Err("ERR this engine was started without --vision".to_string());
    }
    if !geni && !trimmed.starts_with("GEN ") {
        return Err(
            "ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>"
                .to_string(),
        );
    }
    let req = talus_sched::parse_slot_request_line(trimmed).map_err(|e| {
        if e.message.contains("missing token list") || e.message.contains("invalid max_new") {
            "ERR bad request: max_new".to_string()
        } else if e.message.contains("empty token list") {
            "ERR bad request: empty token list".to_string()
        } else {
            format!("ERR {}", e.message)
        }
    })?;
    if req.gen.max_new < 1 {
        return Err("ERR bad request: max_new".to_string());
    }
    if !geni && req.emb_path.is_some() {
        return Err(
            "ERR bad request: invalid token id: expected an integer in [0, 2147483647]".to_string(),
        );
    }
    Ok(serve_req_from_slot_request(
        &req,
        default_pcie_frac,
        default_spec_min_p,
    ))
}

/// Parsed `BPREFILL <slot> <max_new> [k=v ...] [emb_path] <ids>` request.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedServeBprefillRequest {
    pub slot: usize,
    pub short_read: i64,
    pub decode_share: Option<f64>,
    pub gen: ParsedServeGenRequest,
}

/// Thin wrapper over [`talus_sched::parse_slot_request_line`] preserving legacy
/// `BPERR` texts for `qwen4exp` callers and tests.
pub fn parse_serve_bprefill_line(
    line: &str,
    default_pcie_frac: f64,
    default_spec_min_p: f64,
    default_short_read: i64,
    vision: bool,
    n_slots: usize,
) -> Result<ParsedServeBprefillRequest, (Option<usize>, String)> {
    let req = talus_sched::parse_slot_request_line(line).map_err(|e| {
        let msg = match e.slot {
            Some(s) if e.message.contains("invalid max_new") => {
                format!("BPERR {s} invalid max_new")
            }
            _ => e.to_wire_line(),
        };
        (e.slot, msg)
    })?;
    let slot = req
        .slot
        .filter(|&s| s < n_slots)
        .ok_or_else(|| (None, "ERR BPREFILL: invalid slot or max_new".to_string()))?;
    if req.gen.max_new < 1 {
        return Err((Some(slot), format!("BPERR {slot} invalid max_new")));
    }
    if req.gen.logit_bias.is_some() {
        return Err((
            Some(slot),
            format!("BPERR {slot} logit_bias is not supported with continuous batching"),
        ));
    }
    if req.is_vision() && !vision {
        return Err((
            Some(slot),
            format!("BPERR {slot} this engine was started without --vision"),
        ));
    }
    Ok(ParsedServeBprefillRequest {
        slot,
        short_read: req.short_read.unwrap_or(default_short_read),
        decode_share: req.decode_share,
        gen: serve_req_from_slot_request(&req, default_pcie_frac, default_spec_min_p),
    })
}

/// Parses `BGEN <slot> <max_new> <tail>` or `BGENI <slot> <max_new> <tail>` into
/// `(slot, max_new, "GEN 1 <tail>" | "GENI 1 <tail>")`.
pub fn parse_bgen_header(line: &str) -> Option<Result<(usize, i64, String), ()>> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let (bimg, rest) = if let Some(r) = trimmed.strip_prefix("BGENI ") {
        (true, r)
    } else {
        let r = trimmed.strip_prefix("BGEN ")?;
        (false, r)
    };
    let (slot_s, after) = rest.trim_start().split_once(char::is_whitespace)?;
    let Ok(slot) = slot_s.parse::<usize>() else {
        return Some(Err(()));
    };
    let (max_s, tail) = after.trim_start().split_once(char::is_whitespace)?;
    let Ok(max_new) = max_s.parse::<i64>() else {
        return Some(Err(()));
    };
    if max_new < 1 {
        return Some(Err(()));
    }
    let prefix = if bimg { "GENI 1" } else { "GEN 1" };
    Some(Ok((
        slot,
        max_new,
        format!("{prefix} {}", tail.trim_start()),
    )))
}

/// Delegates `img_keys=<hex>,<hex>,...` parsing to [`talus_sched::parse_img_keys_hex`].
#[inline]
pub fn parse_img_keys(v: &str) -> Vec<u64> {
    talus_sched::parse_img_keys_hex(v)
}

/// High-level command kind on the `--serve` line protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeCommandKind {
    Empty,
    Ping,
    Quit,
    Stop,
    Warmup,
    Pin,
    Unpin,
    CheckpointSave,
    CheckpointLoad,
    CheckpointInfo,
    Batch,
    Gen,
    Unknown(String),
}

/// Classifies a single `--serve` stdin protocol line (stripping trailing `\r`/`\n`).
pub fn classify_serve_line(line: &str) -> ServeCommandKind {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return ServeCommandKind::Empty;
    }
    if trimmed == "PING" {
        return ServeCommandKind::Ping;
    }
    if trimmed == "QUIT" {
        return ServeCommandKind::Quit;
    }
    if trimmed == "STOP" {
        return ServeCommandKind::Stop;
    }
    if trimmed == "WARMUP" || trimmed.starts_with("WARMUP ") {
        return ServeCommandKind::Warmup;
    }
    if trimmed == "PIN" || trimmed.starts_with("PIN ") {
        return ServeCommandKind::Pin;
    }
    if trimmed == "UNPIN" {
        return ServeCommandKind::Unpin;
    }
    if trimmed == "CHECKPOINT_SAVE" || trimmed.starts_with("CHECKPOINT_SAVE ") {
        return ServeCommandKind::CheckpointSave;
    }
    if trimmed == "CHECKPOINT_LOAD" || trimmed.starts_with("CHECKPOINT_LOAD ") {
        return ServeCommandKind::CheckpointLoad;
    }
    if trimmed == "CHECKPOINT_INFO" || trimmed.starts_with("CHECKPOINT_INFO ") {
        return ServeCommandKind::CheckpointInfo;
    }
    if trimmed == "BATCH" || trimmed.starts_with("BATCH ") {
        return ServeCommandKind::Batch;
    }
    if trimmed.starts_with("GEN ") || trimmed.starts_with("GENI ") {
        return ServeCommandKind::Gen;
    }
    let first = trimmed.split_whitespace().next().unwrap_or("");
    ServeCommandKind::Unknown(first.to_string())
}

#[cfg(test)]
mod tests {
    #[test]
    fn geni_lines_parse_as_generate_cpp() {
        use super::{parse_img_keys, parse_serve_gen_line, parse_serve_gen_line_v};
        // without --vision: the same ERR as the C++ loop
        assert_eq!(
            parse_serve_gen_line("GENI 8 /tmp/a.sve 1,2,3", 0.0, 0.0).unwrap_err(),
            "ERR this engine was started without --vision"
        );
        let r = parse_serve_gen_line_v(
            "GENI 16 cache=0 img_keys=00ff,1A2b /tmp/x.sve 5,6,7\n",
            0.0,
            0.0,
            true,
        )
        .unwrap();
        assert!(r.geni && r.max_new == 16 && !r.req_cache);
        assert_eq!(r.emb_path, "/tmp/x.sve");
        assert_eq!(r.img_keys, vec![0xff, 0x1a2b]);
        assert_eq!(r.ids, vec![5, 6, 7]);
        // a GEN line on a --vision engine is unchanged
        let g = parse_serve_gen_line_v("GEN 4 1,2", 0.0, 0.0, true).unwrap();
        assert!(!g.geni && g.emb_path.is_empty() && g.ids == vec![1, 2]);
        // GENI with a path but no ids: generate.cpp's "ERR bad request: max_new" (emb_path stays empty)
        assert_eq!(
            parse_serve_gen_line_v("GENI 4 /tmp/x.sve", 0.0, 0.0, true).unwrap_err(),
            "ERR bad request: max_new"
        );
        // img_keys: trailing comma ends cleanly, empty entry / stray char clears, 0x prefix taken
        assert_eq!(parse_img_keys("a,"), vec![0xa]);
        assert_eq!(parse_img_keys("a,,b"), Vec::<u64>::new());
        assert_eq!(parse_img_keys("a;b"), Vec::<u64>::new());
        assert_eq!(parse_img_keys(""), Vec::<u64>::new());
        assert_eq!(parse_img_keys("0x10,ff"), vec![0x10, 0xff]);
        assert_eq!(parse_img_keys("ffffffffffffffffff"), vec![u64::MAX]);
        assert_eq!(
            super::classify_serve_line("GENI 1 x 1"),
            super::ServeCommandKind::Gen
        );
        // D3b-2: the pixel form
        let p = parse_serve_gen_line_v("GENI 8 img_keys=ab img_px=4x2,1x1 @px 1,2", 0.0, 0.0, true)
            .unwrap();
        assert!(p.pixels && p.img_px.as_deref() == Some("4x2,1x1"));
        // the exact C1 gate line shape (one key, one size, long ids) - must parse as the pixel form
        let long_ids = format!("{}476,5215,304,279,7350", "248056,".repeat(150));
        let g = parse_serve_gen_line_v(
            &format!("GENI 8 img_keys=deadbeef img_px=480x320 @px {long_ids}"),
            0.0,
            0.0,
            true,
        )
        .unwrap();
        assert!(g.geni && g.pixels, "geni={} pixels={}", g.geni, g.pixels);
        // @raw is the pixel form's raw sibling: pixels=true, raw=true, framing by img_bytes
        let raw_form = parse_serve_gen_line_v(
            "GENI 8 img_keys=ab img_bytes=100,200 @raw 1,2",
            0.0,
            0.0,
            true,
        )
        .unwrap();
        assert!(raw_form.pixels && raw_form.raw && raw_form.img_px.is_none());
        assert_eq!(raw_form.img_bytes.as_deref(), Some("100,200"));
        // and @px must not read as raw
        assert!(!p.raw);
        assert!(p.img_keys == vec![0xab] && p.ids == vec![1, 2]);
        assert!(!r.pixels && r.img_px.is_none());
    }

    #[test]
    fn bprefill_and_bgen_parsers_match_cpp() {
        use super::{parse_bgen_header, parse_serve_bprefill_line};
        let b = parse_serve_bprefill_line(
            "BPREFILL 2 64 cache=1 decode_share=0.25 img_keys=ab,cd img_bytes=10,20 @raw 1,2,3",
            0.0,
            0.5,
            512,
            true,
            4,
        )
        .unwrap();
        assert_eq!(b.slot, 2);
        assert_eq!(b.short_read, 512);
        assert_eq!(b.decode_share, Some(0.25));
        assert!(b.gen.geni && b.gen.pixels && b.gen.raw);
        assert_eq!(b.gen.max_new, 64);
        assert_eq!(b.gen.img_keys, vec![0xab, 0xcd]);
        assert_eq!(b.gen.img_bytes.as_deref(), Some("10,20"));
        assert_eq!(b.gen.ids, vec![1, 2, 3]);

        let text = parse_serve_bprefill_line(
            "BPREFILL 0 16 short_read=128 10,20,30",
            0.0,
            0.5,
            512,
            true,
            4,
        )
        .unwrap();
        assert_eq!(text.slot, 0);
        assert_eq!(text.short_read, 128);
        assert!(!text.gen.geni);
        assert_eq!(text.gen.ids, vec![10, 20, 30]);

        assert!(parse_serve_bprefill_line("BPREFILL 4 16 1,2", 0.0, 0.5, 512, true, 4).is_err());
        assert_eq!(
            parse_serve_bprefill_line("BPREFILL 2 0 1,2", 0.0, 0.5, 512, true, 4).err(),
            Some((Some(2), "BPERR 2 invalid max_new".to_string()))
        );
        assert_eq!(
            parse_bgen_header("BGEN 1 32 temperature=0 5,6"),
            Some(Ok((1, 32, "GEN 1 temperature=0 5,6".to_string())))
        );
        assert_eq!(
            parse_bgen_header("BGENI 3 12 img_keys=a @raw 7,8"),
            Some(Ok((3, 12, "GENI 1 img_keys=a @raw 7,8".to_string())))
        );
    }

    use super::*;

    #[test]
    fn classify_serve_lines_and_parse_ids() {
        assert_eq!(classify_serve_line("\r\n"), ServeCommandKind::Empty);
        assert_eq!(classify_serve_line("PING\n"), ServeCommandKind::Ping);
        assert_eq!(classify_serve_line("STOP\r\n"), ServeCommandKind::Stop);
        assert_eq!(classify_serve_line("QUIT"), ServeCommandKind::Quit);
        assert_eq!(
            classify_serve_line("GEN max_new=32 1,2,3\n"),
            ServeCommandKind::Gen
        );
        assert_eq!(
            classify_serve_line("BATCH 2 max_new=16\n"),
            ServeCommandKind::Batch
        );
        assert_eq!(parse_i64_list("10,20,30").unwrap(), vec![10, 20, 30]);
        assert!(parse_i64_list("10,bad,30").is_err());
        // talus#92: the C++ serve loop's ERR text, byte for byte
        assert_eq!(
            parse_serve_gen_line("GEN 8 /tmp/x.sve 1,2", 0.0, 0.0).unwrap_err(),
            "ERR bad request: invalid token id: expected an integer in [0, 2147483647]"
        );

        let parsed = parse_serve_gen_line(
            "GEN 64 temperature=0.7 top_k=40 ckpt=0 pin=128 logit_bias=10:1.5 100,200,300\n",
            0.25,
            0.1,
        )
        .unwrap();
        assert_eq!(parsed.max_new, 64);
        assert!((parsed.temperature - 0.7).abs() < 1e-5);
        assert_eq!(parsed.top_k, 40);
        assert_eq!(parsed.req_ckpt, 0);
        assert_eq!(parsed.req_pin, 128);
        assert_eq!(parsed.bias_text.as_deref(), Some("10:1.5"));
        assert_eq!(parsed.ids, vec![100, 200, 300]);
        // CPP_REMOVAL_PLAN Cut 2C: --cpp-engine / TALUS_FN_RUST=0 are gone - the Rust data plane is the only one.
        assert_eq!(
            parse_fn_dump_compare_args(&["talus-cli", "--fn-dump-compare", "/a", "/b"]),
            Some(("/a".to_string(), "/b".to_string()))
        );
    }
}
