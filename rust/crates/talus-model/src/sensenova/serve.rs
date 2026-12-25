//! Stdio engine protocol for SenseNova-Decision-4B (`talus-cli` ↔ `talus-server`).
//!
//! Protocol:
//! - On startup:
//!   - `INFO decision=1 bbox=<0|1> temporal=<0|1> max_ctx=<N> align=<A> vision=<0|1> max_text_tokens=<M> labels=<N>`
//!   - `READY <max_ctx> stop`
//! - Commands:
//!   - `DECIDE <json_bytes> <bin_bytes>\n<json_bytes><bin_bytes>`
//!     - JSON describes one question: `token_ids`, `task` (`choice`/`score`/`noul`/`bbox`/`temporal_grounding`),
//!       `n_options`, `duration`, `media` (list of still-image or video-pair descriptors pointing into `<bin_bytes>`).
//!     - Responds with `DECIDE_OK <result_json>\n` or `ERR <message>\n`.
//!   - `SHRINK` → frees transient workspace & vision cache, responds `SHRINK_OK <bytes>\n`.
//!   - `QUIT` → exits cleanly.

use std::io::{self, BufRead, Read, Write};
use std::sync::Arc;

use crate::vision::{EncodedVisual, VisualSpan};

use super::engine::{DecisionOutput, DecisionQuestionInput, DecisionTaskKind, SenseNovaEngine};
use super::meta::{IMAGE_MAX_TOKENS, IMAGE_MIN_TOKENS, TOKEN_IMAGE_PAD, TOKEN_VIDEO_PAD};
use super::prompt::expand_image_pad_tokens;

/// Parse a minimal flat JSON field extractor for the internal `DECIDE` wire envelope
/// (keeps `talus-model` free of extra crates).
fn json_str<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":\"");
    let start = s.find(&pat)? + pat.len();
    let end = s[start..].find('"')?;
    Some(&s[start..start + end])
}

fn json_u64(s: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":");
    let start = s.find(&pat)? + pat.len();
    let rest = s[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}

fn json_f64(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let start = s.find(&pat)? + pat.len();
    let rest = s[start..].trim_start();
    let end = rest
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E' || c == '+')
        })
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn json_u32_array(s: &str, key: &str) -> Option<Vec<u32>> {
    let pat = format!("\"{key}\":[");
    let start = s.find(&pat)? + pat.len();
    let end = s[start..].find(']')?;
    let body = s[start..start + end].trim();
    if body.is_empty() {
        return Some(Vec::new());
    }
    body.split(',')
        .map(|tok| tok.trim().parse::<u32>().ok())
        .collect()
}

fn json_usize_array(s: &str, key: &str) -> Option<Vec<usize>> {
    json_u32_array(s, key).map(|v| v.into_iter().map(|x| x as usize).collect())
}

struct MediaItem {
    kind: String, // "image_raw" or "video_pair_rgb"
    key: String,
    offset: usize,
    len: usize,
    offset_b: usize,
    len_b: usize,
    w: usize,
    h: usize,
}

fn parse_media_array(s: &str) -> Vec<MediaItem> {
    let pat = "\"media\":[";
    let Some(pos) = s.find(pat) else {
        return Vec::new();
    };
    let rest = &s[pos + pat.len()..];
    let Some(end) = rest.find(']') else {
        return Vec::new();
    };
    let body = rest[..end].trim();
    if body.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = body;
    while let Some(o_start) = cur.find('{') {
        let Some(o_end) = cur[o_start..].find('}') else {
            break;
        };
        let obj = &cur[o_start..o_start + o_end + 1];
        out.push(MediaItem {
            kind: json_str(obj, "kind").unwrap_or("image_raw").to_string(),
            key: json_str(obj, "key").unwrap_or("").to_string(),
            offset: json_u64(obj, "offset").unwrap_or(0) as usize,
            len: json_u64(obj, "len").unwrap_or(0) as usize,
            offset_b: json_u64(obj, "offset_b").unwrap_or(0) as usize,
            len_b: json_u64(obj, "len_b").unwrap_or(0) as usize,
            w: json_u64(obj, "w").unwrap_or(0) as usize,
            h: json_u64(obj, "h").unwrap_or(0) as usize,
        });
        cur = &cur[o_start + o_end + 1..];
    }
    out
}

fn handle_decide(
    engine: &mut SenseNovaEngine,
    hdr_json: &str,
    bin: &[u8],
) -> Result<String, String> {
    let task = json_str(hdr_json, "task").ok_or("missing task")?;
    let mut token_ids = json_u32_array(hdr_json, "token_ids").ok_or("missing token_ids")?;
    let media_items = parse_media_array(hdr_json);
    let has_media = !media_items.is_empty();

    let mut encoded_blocks: Vec<Arc<EncodedVisual>> = Vec::with_capacity(media_items.len());
    let mut is_video = false;
    if !media_items.is_empty() {
        let tower = engine.vision.as_mut().ok_or_else(|| {
            "request contains media but no --mmproj vision tower is loaded".to_string()
        })?;
        for item in &media_items {
            if item.kind == "video_pair_rgb" {
                is_video = true;
                if item.offset + item.len > bin.len() || item.offset_b + item.len_b > bin.len() {
                    return Err("video pair byte slice out of bounds".into());
                }
                let vis = tower.encode_pair_rgb(
                    &item.key,
                    &bin[item.offset..item.offset + item.len],
                    &bin[item.offset_b..item.offset_b + item.len_b],
                    item.w,
                    item.h,
                )?;
                encoded_blocks.push(vis);
            } else {
                if item.offset + item.len > bin.len() {
                    return Err("image byte slice out of bounds".into());
                }
                let vis = tower.encode_raw_bounded(
                    &item.key,
                    &bin[item.offset..item.offset + item.len],
                    IMAGE_MIN_TOKENS,
                    IMAGE_MAX_TOKENS,
                )?;
                encoded_blocks.push(vis);
            }
        }
    }

    // Expand single <|image_pad|> tokens for still images; video prompts already carry expanded
    // <|video_pad|> runs sized to each temporal patch.
    let mut visual_blocks: Vec<(VisualSpan, Arc<EncodedVisual>)> = Vec::new();
    if !encoded_blocks.is_empty() {
        if !is_video {
            let lengths: Vec<usize> = encoded_blocks.iter().map(|v| v.n).collect();
            let already_expanded = token_ids.iter().filter(|&&t| t == TOKEN_IMAGE_PAD).count()
                == lengths.iter().sum::<usize>()
                && lengths.iter().any(|&l| l > 1);
            if !already_expanded {
                token_ids = expand_image_pad_tokens(&token_ids, TOKEN_IMAGE_PAD, &lengths)?;
            }
        }
        let pad_id = if is_video {
            TOKEN_VIDEO_PAD
        } else {
            TOKEN_IMAGE_PAD
        };
        let mut idx = 0usize;
        let mut blk_i = 0usize;
        while idx < token_ids.len() {
            if token_ids[idx] == pad_id {
                let vis = encoded_blocks
                    .get(blk_i)
                    .ok_or_else(|| "more visual pad spans than encoded media blocks".to_string())?;
                let n = vis.n;
                if idx + n > token_ids.len() || token_ids[idx..idx + n].iter().any(|&t| t != pad_id)
                {
                    return Err(format!(
                        "visual pad span at {idx} does not match encoded length {n}"
                    ));
                }
                visual_blocks.push((
                    VisualSpan {
                        token_start: idx,
                        nx: vis.nx,
                        ny: vis.ny,
                    },
                    vis.clone(),
                ));
                blk_i += 1;
                idx += n;
            } else {
                idx += 1;
            }
        }
        if blk_i != encoded_blocks.len() {
            return Err(format!(
                "encoded {} media blocks but found {} pad spans",
                encoded_blocks.len(),
                blk_i
            ));
        }
    }

    let seq_len = token_ids.len();
    let kind = match task {
        "choice" => DecisionTaskKind::Choice {
            n_options: json_u64(hdr_json, "n_options").unwrap_or(2) as usize,
        },
        "score" => DecisionTaskKind::Score {
            n_levels: json_u64(hdr_json, "n_options").unwrap_or(2) as usize,
        },
        "noul" => DecisionTaskKind::Noul,
        "bbox" => DecisionTaskKind::Bbox,
        "temporal_grounding" => DecisionTaskKind::Temporal {
            duration: json_f64(hdr_json, "duration").unwrap_or(0.0),
        },
        other => return Err(format!("unknown decision task {other:?}")),
    };

    let readout_positions = match &kind {
        DecisionTaskKind::Choice { .. }
        | DecisionTaskKind::Score { .. }
        | DecisionTaskKind::Noul => {
            vec![seq_len.saturating_sub(1)]
        }
        DecisionTaskKind::Bbox | DecisionTaskKind::Temporal { .. } => {
            // Re-locate markers after any image_pad expansion.
            let markers = json_usize_array(hdr_json, "marker_ids").unwrap_or_default();
            if !markers.is_empty() {
                let mut pos = Vec::with_capacity(markers.len());
                for m in markers {
                    let found = token_ids
                        .iter()
                        .position(|&t| t as usize == m)
                        .ok_or_else(|| format!("missing localization marker token {m}"))?;
                    pos.push(found);
                }
                pos
            } else {
                json_usize_array(hdr_json, "readout_positions")
                    .ok_or("missing readout_positions / marker_ids")?
            }
        }
    };

    let input = DecisionQuestionInput {
        token_ids,
        visual_blocks,
        readout_positions,
        kind,
        has_media,
    };

    let out = engine.forward_question(&input).map_err(|e| e.to_string())?;

    match out {
        DecisionOutput::Classification { probabilities, .. } => {
            let probs_s: Vec<String> = probabilities.iter().map(|p| format!("{p:.12}")).collect();
            Ok(format!(
                "{{\"kind\":\"classification\",\"input_tokens\":{seq_len},\"probabilities\":[{}]}}",
                probs_s.join(",")
            ))
        }
        DecisionOutput::Bbox(b) => Ok(format!(
            "{{\"kind\":\"bbox\",\"input_tokens\":{seq_len},\"x1\":{:.8},\"y1\":{:.8},\"x2\":{:.8},\"y2\":{:.8},\"confidence\":{:.8}}}",
            b.x1, b.y1, b.x2, b.y2, b.confidence
        )),
        DecisionOutput::Temporal(t) => Ok(format!(
            "{{\"kind\":\"temporal_grounding\",\"input_tokens\":{seq_len},\"norm_start\":{:.8},\"norm_end\":{:.8},\"start_sec\":{:.8},\"end_sec\":{:.8},\"duration\":{:.8},\"confidence\":{:.8}}}",
            t.norm_start, t.norm_end, t.start_sec, t.end_sec, t.duration, t.confidence
        )),
    }
}

/// Run the stdio decision engine protocol until `QUIT` or EOF.
pub fn serve_stdio(engine: &mut SenseNovaEngine) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    let align = engine.vision.as_ref().map(|v| v.info().align).unwrap_or(32);
    let has_vision = usize::from(engine.vision.is_some());
    let has_bbox = usize::from(engine.meta().has_bbox);
    let has_temporal = usize::from(engine.meta().has_temporal);
    writeln!(
        writer,
        "INFO decision=1 bbox={has_bbox} temporal={has_temporal} max_ctx={} align={align} vision={has_vision} max_text_tokens={} labels={}",
        engine.max_ctx,
        engine.meta().max_text_tokens,
        engine.meta().labels.len(),
    )?;
    writeln!(writer, "READY {} stop", engine.max_ctx)?;
    writer.flush()?;

    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let cmd = line.trim();
        if cmd.is_empty() {
            continue;
        }
        if cmd == "QUIT" {
            break;
        }
        if cmd == "SHRINK" {
            let freed = engine.shrink();
            writeln!(writer, "SHRINK_OK {freed}")?;
            writer.flush()?;
            continue;
        }
        if let Some(rest) = cmd.strip_prefix("DECIDE ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() != 2 {
                writeln!(writer, "ERR malformed DECIDE header")?;
                writer.flush()?;
                continue;
            }
            let (Ok(json_len), Ok(bin_len)) =
                (parts[0].parse::<usize>(), parts[1].parse::<usize>())
            else {
                writeln!(writer, "ERR malformed DECIDE lengths")?;
                writer.flush()?;
                continue;
            };
            let mut json_buf = vec![0u8; json_len];
            let mut bin_buf = vec![0u8; bin_len];
            reader.read_exact(&mut json_buf)?;
            reader.read_exact(&mut bin_buf)?;
            let hdr_json = match std::str::from_utf8(&json_buf) {
                Ok(s) => s,
                Err(_) => {
                    writeln!(writer, "ERR non-UTF8 DECIDE JSON")?;
                    writer.flush()?;
                    continue;
                }
            };
            match handle_decide(engine, hdr_json, &bin_buf) {
                Ok(res_json) => writeln!(writer, "DECIDE_OK {res_json}")?,
                Err(msg) => writeln!(writer, "ERR {}", msg.replace('\n', " "))?,
            }
            writer.flush()?;
            continue;
        }
        writeln!(writer, "ERR unsupported command on decision engine")?;
        writer.flush()?;
    }
    Ok(())
}
