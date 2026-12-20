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

/// Checks whether the pure-Rust Flash-Next data plane is selected (default unless `TALUS_FN_RUST=0`,
/// `TALUS_FN_CPP=1`, or `--cpp-engine`). `--batch` / `--slots` do not force the C++ engine here:
/// the engine's own serve-loop handover (`generate.cpp`) keeps the batch windows on the C++ loop
/// when asked, and the shared-KV-pool flags (`--kv-resident` / `--kv-pool-tokens`) live in the
/// serve context's request hooks, which both loops drive (talus#1614).
pub fn use_rust_engine<S: AsRef<str>>(argv: &[S]) -> bool {
    if argv.iter().any(|a| a.as_ref() == "--cpp-engine") {
        return false;
    }
    if let Ok(v) = std::env::var("TALUS_FN_CPP") {
        let trimmed = v.trim();
        if !trimmed.is_empty() && trimmed != "0" && !trimmed.eq_ignore_ascii_case("false") {
            return false;
        }
    }
    if argv.iter().any(|a| a.as_ref() == "--rust-engine") {
        return true;
    }
    if let Ok(v) = std::env::var("TALUS_FN_RUST") {
        let trimmed = v.trim();
        if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
            return false;
        }
        if !trimmed.is_empty() {
            return true;
        }
    }
    true
}

/// Returns `true` when the C++ Flash-Next data plane is selected (pure-Rust is the default unless `TALUS_FN_RUST=0`,
/// `TALUS_FN_CPP=1`, or `--cpp-engine`).
pub fn use_cpp_engine<S: AsRef<str>>(argv: &[S]) -> bool {
    !use_rust_engine(argv)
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

/// Parses a `GEN <max_new> [key=val ...] <id,id,...>` protocol line.
pub fn parse_serve_gen_line(
    line: &str,
    default_pcie_frac: f64,
    default_spec_min_p: f64,
) -> Result<ParsedServeGenRequest, String> {
    parse_serve_gen_line_v(line, default_pcie_frac, default_spec_min_p, false)
}

/// `GEN` / `GENI`  S12-v: `vision` = the engine runs `--vision` and this loop takes pictures). Same grammar and
/// ERR texts as generate.cpp: keys, then for GENI the embeddings file (first token without `=`), then the ids.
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
    let Some(rest) = trimmed.strip_prefix(if geni { "GENI " } else { "GEN " }) else {
        return Err(
            "ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>"
                .to_string(),
        );
    };
    let rest = rest.trim_start_matches(' ');
    let Some(sp_idx) = rest.find(' ') else {
        return Err("ERR bad request: max_new".to_string());
    };
    let max_new_str = &rest[..sp_idx];
    let max_new = max_new_str
        .parse::<i64>()
        .map_err(|_| "ERR bad request: max_new".to_string())?;
    if max_new < 1 {
        return Err("ERR bad request: max_new".to_string());
    }

    let mut req = ParsedServeGenRequest {
        max_new,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 20,
        min_p: 0.0,
        penalty_last_n: 0,
        penalty_repeat: 1.0,
        penalty_freq: 0.0,
        penalty_present: 0.0,
        seed: 0,
        pcie_frac: default_pcie_frac,
        spec_min_p: default_spec_min_p,
        aux_cpus: -1,
        req_cvec: 1,
        req_ckpt: 1,
        req_pin: 0,
        req_ignore_eos: false,
        req_cache: true,
        bias_text: None,
        ids: Vec::new(),
        geni,
        emb_path: String::new(),
        img_keys: Vec::new(),
        pixels: false,
        img_px: None,
        raw: false,
        img_bytes: None,
        vid_keys: None,
        vid_frames: None,
        vid_pad: None,
    };

    let mut cursor = &rest[sp_idx..];
    loop {
        cursor = cursor.trim_start_matches(' ');
        if cursor.is_empty() {
            break;
        }
        let tok_end = cursor.find(' ').unwrap_or(cursor.len());
        let tok = &cursor[..tok_end];
        let Some(eq) = tok.find('=') else {
            break;
        };
        let key = &tok[..eq];
        let val = &tok[eq + 1..];
        let fv = val.parse::<f32>().unwrap_or(0.0);
        let iv = val.parse::<i32>().unwrap_or(0);
        match key {
            "logit_bias" => req.bias_text = Some(val.to_string()),
            "cvec" => req.req_cvec = iv,
            "ckpt" => req.req_ckpt = if iv != 0 { 1 } else { 0 },
            "ignore_eos" => req.req_ignore_eos = iv != 0,
            "cache" => req.req_cache = iv != 0,
            "pin" => req.req_pin = val.parse::<i64>().unwrap_or(0).max(0),
            "temperature" => req.temperature = fv,
            "top_p" => req.top_p = fv,
            "top_k" => req.top_k = iv,
            "min_p" => req.min_p = fv,
            "penalty_last_n" => req.penalty_last_n = iv,
            "penalty_repeat" => req.penalty_repeat = fv,
            "penalty_freq" => req.penalty_freq = fv,
            "penalty_present" => req.penalty_present = fv,
            "seed" => req.seed = val.parse::<u64>().unwrap_or(0),
            "pcie_frac" => req.pcie_frac = (fv as f64).clamp(0.0, 1.0),
            "spec_min_p" => req.spec_min_p = (fv as f64).clamp(0.0, 1.0),
            "aux_cpus" => req.aux_cpus = if iv != 0 { 1 } else { 0 },
            "img_keys" => req.img_keys = parse_img_keys(val),
            "img_px" => req.img_px = Some(val.to_string()),
            "img_bytes" => req.img_bytes = Some(val.to_string()),
            "vid_keys" => req.vid_keys = Some(val.to_string()),
            "vid_frames" => req.vid_frames = Some(val.parse::<i64>().unwrap_or(0)),
            "vid_pad" => req.vid_pad = Some(val.parse::<i64>().unwrap_or(0)),
            _ => {}
        }
        cursor = &cursor[tok_end..];
    }
    if geni {
        // generate.cpp: the path is the next token; with no space after it the request is malformed (no ids)
        let c = cursor.trim_start_matches(' ');
        match c.find(' ') {
            Some(gap) => {
                req.emb_path = c[..gap].to_string();
                // @raw is the pixel form's sibling: same framing machinery, but the
                // tower decodes and the frame is sized by img_bytes
                req.pixels = matches!(req.emb_path.as_str(), "@px" | "@raw");
                req.raw = req.emb_path == "@raw";
                cursor = &c[gap..];
            }
            None => return Err("ERR bad request: max_new".to_string()),
        }
    }

    let ids_str = cursor.trim();
    if ids_str.is_empty() {
        return Err("ERR bad request: empty token list".to_string());
    }
    let ids = parse_i64_list(ids_str).map_err(|e| format!("ERR bad request: {e}"))?;
    if ids.is_empty() {
        return Err("ERR bad request: empty token list".to_string());
    }
    req.ids = ids;
    Ok(req)
}

/// Parsed `BPREFILL <slot> <max_new> [k=v ...] [emb_path] <ids>` request.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedServeBprefillRequest {
    pub slot: usize,
    pub short_read: i64,
    pub decode_share: Option<f64>,
    pub gen: ParsedServeGenRequest,
}

/// Parses `BPREFILL <slot> <max_new> [k=v ...] [emb_path] <id,id,...>` matching `generate.cpp`.
pub fn parse_serve_bprefill_line(
    line: &str,
    default_pcie_frac: f64,
    default_spec_min_p: f64,
    default_short_read: i64,
    vision: bool,
    n_slots: usize,
) -> Result<ParsedServeBprefillRequest, (Option<usize>, String)> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let Some(rest) = trimmed.strip_prefix("BPREFILL ") else {
        return Err((None, "ERR BPREFILL: invalid slot or max_new".to_string()));
    };
    let rest = rest.trim_start_matches(' ');
    let Some(sp1) = rest.find(' ') else {
        return Err((None, "ERR BPREFILL: invalid slot or max_new".to_string()));
    };
    let slot_i = rest[..sp1]
        .parse::<isize>()
        .map_err(|_| (None, "ERR BPREFILL: invalid slot or max_new".to_string()))?;
    if slot_i < 0 || (slot_i as usize) >= n_slots {
        return Err((None, "ERR BPREFILL: invalid slot or max_new".to_string()));
    }
    let slot = slot_i as usize;
    let rest2 = rest[sp1..].trim_start_matches(' ');
    let Some(sp2) = rest2.find(' ') else {
        return Err((Some(slot), format!("BPERR {slot} invalid max_new")));
    };
    let max_new = rest2[..sp2]
        .parse::<i64>()
        .map_err(|_| (Some(slot), format!("BPERR {slot} invalid max_new")))?;
    if max_new < 1 {
        return Err((Some(slot), format!("BPERR {slot} invalid max_new")));
    }

    let mut req = ParsedServeGenRequest {
        max_new,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 20,
        min_p: 0.0,
        penalty_last_n: 0,
        penalty_repeat: 1.0,
        penalty_freq: 0.0,
        penalty_present: 0.0,
        seed: 0,
        pcie_frac: default_pcie_frac,
        spec_min_p: default_spec_min_p,
        aux_cpus: -1,
        req_cvec: 1,
        req_ckpt: 1,
        req_pin: 0,
        req_ignore_eos: false,
        req_cache: true,
        bias_text: None,
        ids: Vec::new(),
        geni: false,
        emb_path: String::new(),
        img_keys: Vec::new(),
        pixels: false,
        img_px: None,
        raw: false,
        img_bytes: None,
        vid_keys: None,
        vid_frames: None,
        vid_pad: None,
    };
    let mut short_read = default_short_read;
    let mut decode_share: Option<f64> = None;

    let mut cursor = &rest2[sp2..];
    loop {
        cursor = cursor.trim_start_matches(' ');
        if cursor.is_empty() {
            break;
        }
        let tok_end = cursor.find(' ').unwrap_or(cursor.len());
        let tok = &cursor[..tok_end];
        let Some(eq) = tok.find('=') else {
            break;
        };
        let key = &tok[..eq];
        let val = &tok[eq + 1..];
        let fv = val.parse::<f32>().unwrap_or(0.0);
        let iv = val.parse::<i32>().unwrap_or(0);
        match key {
            "logit_bias" => {
                return Err((
                    Some(slot),
                    format!("BPERR {slot} logit_bias is not supported with continuous batching"),
                ));
            }
            "cvec" => req.req_cvec = iv,
            "ckpt" => req.req_ckpt = if iv != 0 { 1 } else { 0 },
            "ignore_eos" => req.req_ignore_eos = iv != 0,
            "cache" => req.req_cache = iv != 0,
            "pin" => req.req_pin = val.parse::<i64>().unwrap_or(0).max(0),
            "short_read" => short_read = val.parse::<i64>().unwrap_or(0).max(0),
            "temperature" => req.temperature = fv,
            "top_p" => req.top_p = fv,
            "top_k" => req.top_k = iv,
            "min_p" => req.min_p = fv,
            "penalty_last_n" => req.penalty_last_n = iv,
            "penalty_repeat" => req.penalty_repeat = fv,
            "penalty_freq" => req.penalty_freq = fv,
            "penalty_present" => req.penalty_present = fv,
            "seed" => req.seed = val.parse::<u64>().unwrap_or(0),
            "pcie_frac" => req.pcie_frac = (fv as f64).clamp(0.0, 1.0),
            "spec_min_p" => req.spec_min_p = (fv as f64).clamp(0.0, 1.0),
            "aux_cpus" => req.aux_cpus = if iv != 0 { 1 } else { 0 },
            "decode_share" => decode_share = Some((fv as f64).max(0.0)),
            "img_keys" => req.img_keys = parse_img_keys(val),
            "img_px" => req.img_px = Some(val.to_string()),
            "img_bytes" => req.img_bytes = Some(val.to_string()),
            "vid_keys" => req.vid_keys = Some(val.to_string()),
            "vid_frames" => req.vid_frames = Some(val.parse::<i64>().unwrap_or(0)),
            "vid_pad" => req.vid_pad = Some(val.parse::<i64>().unwrap_or(0)),
            _ => {}
        }
        cursor = &cursor[tok_end..];
    }

    let c = cursor.trim_start_matches(' ');
    if let Some(gap) = c.find(' ') {
        let first_tok = &c[..gap];
        if first_tok == "@raw"
            || first_tok == "@px"
            || (!first_tok.is_empty()
                && first_tok
                    .bytes()
                    .any(|b| !matches!(b, b'0'..=b'9' | b',' | b'-')))
        {
            req.geni = true;
            req.emb_path = first_tok.to_string();
            req.pixels = matches!(req.emb_path.as_str(), "@px" | "@raw");
            req.raw = req.emb_path == "@raw";
            cursor = &c[gap..];
        }
    }
    if req.geni && !vision {
        return Err((
            Some(slot),
            format!("BPERR {slot} this engine was started without --vision"),
        ));
    }

    let ids_str = cursor.trim();
    if ids_str.is_empty() {
        return Err((
            Some(slot),
            format!("BPERR {slot} bad request: empty token list"),
        ));
    }
    let ids = parse_i64_list(ids_str)
        .map_err(|e| (Some(slot), format!("BPERR {slot} bad request: {e}")))?;
    if ids.is_empty() {
        return Err((
            Some(slot),
            format!("BPERR {slot} bad request: empty token list"),
        ));
    }
    req.ids = ids;
    Ok(ParsedServeBprefillRequest {
        slot,
        short_read,
        decode_share,
        gen: req,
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
    let rest = rest.trim_start_matches(' ');
    let Some(sp1) = rest.find(' ') else {
        return Some(Err(()));
    };
    let Ok(slot) = rest[..sp1].parse::<isize>() else {
        return Some(Err(()));
    };
    if slot < 0 {
        return Some(Err(()));
    }
    let rest2 = rest[sp1..].trim_start_matches(' ');
    let Some(sp2) = rest2.find(' ') else {
        return Some(Err(()));
    };
    let Ok(max_new) = rest2[..sp2].parse::<i64>() else {
        return Some(Err(()));
    };
    if max_new < 1 {
        return Some(Err(()));
    }
    let prefix = if bimg { "GENI 1" } else { "GEN 1" };
    Some(Ok((
        slot as usize,
        max_new,
        format!("{prefix}{}", &rest2[sp2..]),
    )))
}

/// `img_keys=<hex>,<hex>,...` as generate.cpp: strtoull base 16 per entry; an empty entry or a stray character clears the
/// whole list (the request then falls back to the embeddings' hash).
pub fn parse_img_keys(v: &str) -> Vec<u64> {
    // generate.cpp's loop: `v = strtoull(q, &qe, 16)`; no digits -> clear; then q = qe + 1 after ',' (so a trailing ',' ends
    // the list cleanly) or stop at the end; any other character -> clear.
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
            k += 2; // strtoull's optional 0x prefix (only taken when a hex digit follows)
        }
        let d0 = k;
        while k < b.len() && b[k].is_ascii_hexdigit() {
            k += 1;
        }
        if k == d0 {
            return Vec::new();
        }
        out.push(u64::from_str_radix(&v[d0..k], 16).unwrap_or(u64::MAX)); // strtoull saturates
        if k < b.len() && b[k] == b',' {
            q = k + 1;
        } else if k == b.len() {
            q = k;
        } else {
            return Vec::new();
        }
    }
    out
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
        assert!(use_cpp_engine(&["talus-cli", "--cpp-engine"]));
        // neither the batch slots nor the shared KV pool force the C++ loop any more: the
        // engine hands the batch windows to C++ itself (`generate.cpp`'s handover gate), and
        // the pool lives in the serve-context hooks both loops drive (talus#1614)
        assert!(use_rust_engine(&["talus-cli", "--batch", "4", "--serve"]));
        assert!(use_rust_engine(&["talus-cli", "--slots", "4", "--serve"]));
        assert!(use_rust_engine(&[
            "talus-cli",
            "--kv-pool-tokens",
            "524288",
            "--serve"
        ]));
        assert!(use_rust_engine(&["talus-cli", "--serve"]));
        assert!(!use_cpp_engine(&["talus-cli", "--serve"]));
        assert!(use_rust_engine(&["talus-cli", "--rust-engine", "--serve"]));
        assert!(!use_cpp_engine(&["talus-cli", "--rust-engine", "--serve"]));
        assert_eq!(
            parse_fn_dump_compare_args(&["talus-cli", "--fn-dump-compare", "/a", "/b"]),
            Some(("/a".to_string(), "/b".to_string()))
        );
    }
}
