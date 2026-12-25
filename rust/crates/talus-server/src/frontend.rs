//! Chat template rendering, OpenAI & Anthropic request normalization, and streaming `OutputParser`
//! (`<think>` reasoning, Qwen XML `<function=...><parameter=...>`, JSON tool calls, and GLM `<arg_key>...<arg_value>`).

use crate::code_span::CodeSpans;
use crate::json::{next_hex_id, JsonValue};

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = concat!("</", "think>");
pub const TOOL_OPEN: &str = "<tool_call>";
pub const TOOL_CLOSE: &str = "</tool_call>";
pub const MISTRAL_TOOL_OPEN: &str = "[TOOL_CALLS]";
pub const MISTRAL_ARGS_SEP: &str = "[ARGS]";
pub const FUNC_OPEN: &str = concat!("<function", "=");
pub const FUNC_CLOSE: &str = "</function>";
pub const ARG_KEY_OPEN: &str = "<arg_key>";
pub const ARG_KEY_CLOSE: &str = "</arg_key>";
pub const ARG_VAL_OPEN: &str = "<arg_value>";
pub const ARG_VAL_CLOSE: &str = "</arg_value>";

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: JsonValue,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EventKind {
    Reasoning,
    Content,
    ToolStart,
    ToolArgs,
    ToolCall,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub kind: EventKind,
    pub text: String,
    pub call: Option<ToolCall>,
}

impl Event {
    pub fn reasoning(text: impl Into<String>) -> Self {
        Self {
            kind: EventKind::Reasoning,
            text: text.into(),
            call: None,
        }
    }

    pub fn content(text: impl Into<String>) -> Self {
        Self {
            kind: EventKind::Content,
            text: text.into(),
            call: None,
        }
    }

    pub fn tool_start(call: ToolCall) -> Self {
        Self {
            kind: EventKind::ToolStart,
            text: String::new(),
            call: Some(call),
        }
    }

    pub fn tool_args(text: impl Into<String>, call: ToolCall) -> Self {
        Self {
            kind: EventKind::ToolArgs,
            text: text.into(),
            call: Some(call),
        }
    }

    pub fn tool_call(call: ToolCall) -> Self {
        Self {
            kind: EventKind::ToolCall,
            text: String::new(),
            call: Some(call),
        }
    }
}

/// Chat-template reasoning-effort dialect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TemplateDialect {
    /// Default Qwen3.8-Flash-Next / generic ChatML dialect (`high` -> `xhigh`, `medium` passed through).
    #[default]
    Default,
    /// Qwen4-35B-A3B dialect (`xhigh`, `high`, `low`, `off`; `medium` -> `high`, `max` -> `xhigh`,
    /// `off`/`none` -> `enable_thinking=false` without conflicting `reasoning_effort`).
    Qwen4,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TemplateKwargs {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
    pub add_generation_prompt: bool,
}

impl TemplateKwargs {
    pub fn thinking_enabled(&self) -> bool {
        self.enable_thinking != Some(false)
            && !matches!(self.reasoning_effort.as_deref(), Some("off"))
    }

    /// Normalize `(enable_thinking, reasoning_effort)` so Qwen4's chat template never raises on
    /// unsupported effort words (`medium`, `max`, `none`) or conflicting pairs.
    pub fn normalized_for_qwen4(&self) -> Self {
        let mut out = self.clone();
        if let Some(ref eff) = out.reasoning_effort {
            match eff.trim().to_ascii_lowercase().as_str() {
                "none" | "off" | "minimal" | "disabled" | "false" => {
                    out.reasoning_effort = None;
                    out.enable_thinking = Some(false);
                }
                "low" => out.reasoning_effort = Some("low".to_string()),
                "medium" | "high" => out.reasoning_effort = Some("high".to_string()),
                "xhigh" | "max" | "maximum" => out.reasoning_effort = Some("xhigh".to_string()),
                _ => out.reasoning_effort = Some("high".to_string()),
            }
        }
        if out.enable_thinking == Some(false)
            || (out.enable_thinking == Some(true) && out.reasoning_effort.as_deref() == Some("off"))
        {
            out.reasoning_effort = None;
        }
        out
    }

    /// Normalize `reasoning_effort` for Mistral 5 / NemoChonk (`low`, `high`, or `max`).
    pub fn normalized_for_nemochonk(&self) -> Self {
        let mut out = self.clone();
        if let Some(ref eff) = out.reasoning_effort {
            out.reasoning_effort = Some(match eff.trim().to_ascii_lowercase().as_str() {
                "none" | "off" | "minimal" | "disabled" | "false" | "low" => "low".to_string(),
                "medium" | "high" => "high".to_string(),
                "xhigh" | "max" | "maximum" => "max".to_string(),
                _ => "high".to_string(),
            });
        } else if out.enable_thinking == Some(false) {
            out.reasoning_effort = Some("low".to_string());
        }
        out
    }
}

/// Message suffix of a non-text content part refusal; `content_err_code` maps it to `unsupported_content`.
pub const UNSUPPORTED_CONTENT_SUFFIX: &str = " input is not supported by this model";

/// The 400 message for a non-text content part (`image input is not supported by this model`, ...).
pub fn unsupported_content_msg(part_type: &str, part: &JsonValue) -> String {
    let t = part_type.to_ascii_lowercase();
    let kind = if t.contains("image")
        || part.contains_key("image")
        || part.contains_key("image_url")
        || part.contains_key("source")
    {
        "image"
    } else if t.contains("audio") {
        "audio"
    } else if t.contains("video") {
        "video"
    } else if t.contains("file") || t == "document" {
        "file"
    } else {
        "non-text"
    };
    format!("{kind}{UNSUPPORTED_CONTENT_SUFFIX}")
}

/// The OpenAI error `code` for a request error message: `unsupported_content` for a refused non-text part.
pub fn content_err_code(msg: &str) -> Option<&'static str> {
    msg.ends_with(UNSUPPORTED_CONTENT_SUFFIX)
        .then_some("unsupported_content")
}

// ------------------------------------------------------------- vision intake (port of serve/frontend.py's IMAGE_PARTS, _image_source, _parts_of, images_of)

/// The content part types that carry a picture (frontend.py's IMAGE_PARTS): OpenAI chat,
/// Responses-style, and Anthropic spellings.
pub const IMAGE_PART_TYPES: &[&str] = &["image_url", "input_image", "image"];

/// The content part types that carry a video (the IMAGE_PARTS spelling family's own
/// video siblings, as `encoding_qwen4.py`'s `("video", "video_url")` branch does):
/// OpenAI chat `video_url`, Responses-style `input_video`, and the Anthropic
/// `{"type":"video","source":…}` spelling.
pub const VIDEO_PART_TYPES: &[&str] = &["video_url", "input_video", "video"];

/// Is this content field a part list carrying a picture?
pub fn has_image_parts(content: Option<&JsonValue>) -> bool {
    content.and_then(|v| v.as_array()).is_some_and(|parts| {
        parts.iter().any(|p| {
            p.get_str("type")
                .is_some_and(|t| IMAGE_PART_TYPES.contains(&t))
        })
    })
}

/// Is this content field a part list carrying a video?
pub fn has_video_parts(content: Option<&JsonValue>) -> bool {
    content.and_then(|v| v.as_array()).is_some_and(|parts| {
        parts.iter().any(|p| {
            p.get_str("type")
                .is_some_and(|t| VIDEO_PART_TYPES.contains(&t))
        })
    })
}

/// A picture part's source as one string (frontend.py's `_image_source`): a `data:` URL, an
/// http(s) URL, or a local file path. OpenAI: `{"type":"image_url","image_url":{"url":…}}` (or
/// `"image_url": "…"`); Responses: `{"type":"input_image","image_url": …}`; Anthropic:
/// `{"type":"image","source":{"type":"base64",…}}` (folded into a data URL) or a url/path source.
pub fn image_source(part: &JsonValue) -> String {
    if part.get_str("type") == Some("image") {
        return match part.get("source") {
            Some(src) if src.get_str("type") == Some("base64") => format!(
                "data:{};base64,{}",
                src.get_str("media_type").unwrap_or("image/png"),
                src.get_str("data").unwrap_or("")
            ),
            Some(src) => src
                .get_str("url")
                .or_else(|| src.get_str("path"))
                .unwrap_or("")
                .to_string(),
            None => String::new(),
        };
    }
    match part.get("image_url") {
        Some(v) if v.is_object() => v.get_str("url").unwrap_or("").to_string(),
        Some(v) => v.as_str().unwrap_or("").to_string(),
        None => String::new(),
    }
}

/// A video part's source as one string (the `image_source` spelling family's own
/// video sibling): OpenAI `{"type":"video_url","video_url":…}` (object or bare
/// string); Responses `{"type":"input_video","video_url": …}`; Anthropic
/// `{"type":"video","source":{"type":"base64",…}}` (folded into a data URL) or a
/// url/path source.
pub fn video_source(part: &JsonValue) -> String {
    if part.get_str("type") == Some("video") {
        return match part.get("source") {
            Some(src) if src.get_str("type") == Some("base64") => format!(
                "data:{};base64,{}",
                src.get_str("media_type").unwrap_or("video/mp4"),
                src.get_str("data").unwrap_or("")
            ),
            Some(src) => src
                .get_str("url")
                .or_else(|| src.get_str("path"))
                .unwrap_or("")
                .to_string(),
            None => String::new(),
        };
    }
    match part.get("video_url") {
        Some(v) if v.is_object() => v.get_str("url").unwrap_or("").to_string(),
        Some(v) => v.as_str().unwrap_or("").to_string(),
        None => String::new(),
    }
}

/// Content for the template (`_parts_of`): a plain string when there is no picture — unchanged
/// flattening, including the 400 refusal of a picture part on a server without a vision encoder —
/// otherwise the template's list form: `{"type":"text","text":…}` and `{"type":"image","source":…}`
/// items in part order.
pub fn content_for_template(
    content: Option<&JsonValue>,
    vision_on: bool,
) -> Result<JsonValue, String> {
    if !vision_on || !(has_image_parts(content) || has_video_parts(content)) {
        return text_of_content(content).map(JsonValue::from);
    }
    let parts = content
        .and_then(|v| v.as_array())
        .expect("has_image_parts checked");
    let mut items = Vec::new();
    for p in parts {
        let t = p.get_str("type").unwrap_or("text");
        if IMAGE_PART_TYPES.contains(&t) {
            let src = image_source(p);
            if src.is_empty() {
                return Err(format!("vision: the {t} content part carries no source"));
            }
            items.push(JsonValue::obj(vec![
                ("type", JsonValue::from("image")),
                ("source", JsonValue::from(src.as_str())),
            ]));
        } else if VIDEO_PART_TYPES.contains(&t) {
            let src = video_source(p);
            if src.is_empty() {
                return Err(format!("vision: the {t} content part carries no source"));
            }
            items.push(JsonValue::obj(vec![
                ("type", JsonValue::from("video")),
                ("source", JsonValue::from(src.as_str())),
            ]));
        } else if t == "refusal" {
            // as in text_of_content: a refusal replayed from history renders nothing
        } else if t == "text" || t == "input_text" || t == "output_text" || p.contains_key("text") {
            items.push(JsonValue::obj(vec![
                ("type", JsonValue::from("text")),
                ("text", JsonValue::from(p.get_str("text").unwrap_or(""))),
            ]));
        } else {
            // audio, file, ...: refused as on a text-only server (a v1 gap: a request mixing a
            // picture and an audio part still refuses the audio)
            return Err(unsupported_content_msg(t, p));
        }
    }
    Ok(JsonValue::Array(items))
}

/// The picture sources of a *normalized* conversation, in prompt order (`images_of`): the
/// `{"type":"image"}` items `content_for_template` produced, message by message. The splice
/// assigns embeddings in this order, and the renderer lays the markers in the same order.
pub fn extract_image_sources(messages: &[JsonValue]) -> Vec<String> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(items) = m.get("content").and_then(|c| c.as_array()) {
            for item in items {
                if item.get_str("type") == Some("image") {
                    out.push(item.get_str("source").unwrap_or("").to_string());
                }
            }
        }
    }
    out
}

/// The media sources of a *normalized* conversation, in prompt order: `(is_video,
/// source)`.  The splice assigns embeddings in this order (a video's frames stand
/// in for the video, in sampling order), and the renderer lays the markers in the
/// same order.
pub fn extract_media_sources(messages: &[JsonValue]) -> Vec<(bool, String)> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(items) = m.get("content").and_then(|c| c.as_array()) {
            for item in items {
                if item.get_str("type") == Some("image") {
                    out.push((false, item.get_str("source").unwrap_or("").to_string()));
                } else if item.get_str("type") == Some("video") {
                    out.push((true, item.get_str("source").unwrap_or("").to_string()));
                }
            }
        }
    }
    out
}

/// The id-level splice of server.py's GENI block: the template writes exactly one `<|image_pad|>`
/// per picture, right after its `<|vision_start|>`; each such pair expands to that picture's rows
/// (`pad` repeated `n` times, prompt order). A lone pad is a quoted marker in message text and
/// re-becomes its plain-BPE bytes (`literal`), as server.py's `parse_special=False` did.
/// Err: the marker count and the picture count disagree.
pub fn splice_image_ids(
    ids: &[u32],
    n_rows: &[i64],
    pad: u32,
    start: u32,
    literal: &[u32],
) -> Result<Vec<u32>, String> {
    let mismatch = || "the prompt and its images do not match".to_string();
    let mut out = Vec::with_capacity(ids.len());
    let mut k = 0usize;
    for (j, &t) in ids.iter().enumerate() {
        if t == pad && j > 0 && ids[j - 1] == start {
            let n = *n_rows.get(k).ok_or_else(mismatch)? as usize;
            out.resize(out.len() + n, pad);
            k += 1;
        } else if t == pad {
            out.extend_from_slice(literal);
        } else {
            out.push(t);
        }
    }
    if k != n_rows.len() {
        return Err(mismatch());
    }
    Ok(out)
}

/// The video sibling of `splice_image_ids`: the template writes exactly one
/// `<|video_pad|>` per video, right after its `<|vision_start|>`; the pair expands
/// to that video's frame rows (its frames' pads, one after another, in sampling
/// order).  A lone pad is a quoted marker in message text and re-becomes its
/// plain-BPE bytes (`literal`).  Err: the marker count and the video count disagree.
pub fn splice_video_ids(
    ids: &[u32],
    n_rows: &[i64],
    pad: u32,
    start: u32,
    literal: &[u32],
) -> Result<Vec<u32>, String> {
    let mismatch = || "the prompt and its videos do not match".to_string();
    let mut out = Vec::with_capacity(ids.len());
    let mut k = 0usize;
    for (j, &t) in ids.iter().enumerate() {
        if t == pad && j > 0 && ids[j - 1] == start {
            let n = *n_rows.get(k).ok_or_else(mismatch)? as usize;
            out.resize(out.len() + n, pad);
            k += 1;
        } else if t == pad {
            out.extend_from_slice(literal);
        } else {
            out.push(t);
        }
    }
    if k != n_rows.len() {
        return Err(mismatch());
    }
    Ok(out)
}

/// Mistral 5 / NemoChonk Pixtral image splice: the template writes one `[IMG]` per picture;
/// each expands to `n` copies of `[IMG]` (replaced with the Pixtral tower's rows, which already
/// include `[IMG_BREAK]` row separators) followed by one `[IMG_END]`.
pub fn splice_nemochonk_ids(
    ids: &[u32],
    n_rows: &[i64],
    img_tok: u32,
    img_end: u32,
) -> Result<Vec<u32>, String> {
    let mismatch = || "the prompt and its images do not match".to_string();
    let mut out = Vec::with_capacity(ids.len());
    let mut k = 0usize;
    for &t in ids {
        if t == img_tok {
            let n = *n_rows.get(k).ok_or_else(mismatch)? as usize;
            out.resize(out.len() + n, img_tok);
            out.push(img_end);
            k += 1;
        } else {
            out.push(t);
        }
    }
    if k != n_rows.len() {
        return Err(mismatch());
    }
    Ok(out)
}

/// The gemma-4 sibling of `splice_image_ids`: the template writes exactly one
/// `<|image|>` (soft) per picture; each expands to `<|image>` + that picture's rows
/// (`soft` repeated `n` times, prompt order) + `<image|>`.  A count mismatch is a
/// 400.  (Engine-side: the tower's actual grids must match these predictions —
/// the GENI `img_px=` check fails the request on drift.)
pub fn splice_gemma4_ids(
    ids: &[u32],
    n_rows: &[i64],
    soft: u32,
    start: u32,
    end: u32,
) -> Result<Vec<u32>, String> {
    let mismatch = || "the prompt and its images do not match".to_string();
    let mut out = Vec::with_capacity(ids.len());
    let mut k = 0usize;
    for &t in ids {
        if t == soft {
            let n = *n_rows.get(k).ok_or_else(mismatch)? as usize;
            out.push(start);
            out.resize(out.len() + n, soft);
            out.push(end);
            k += 1;
        } else {
            out.push(t);
        }
    }
    if k != n_rows.len() {
        return Err(mismatch());
    }
    Ok(out)
}

/// Extract text from a content field (string, array of content parts, or null).
pub fn text_of_content(content: Option<&JsonValue>) -> Result<String, String> {
    match content {
        None | Some(JsonValue::Null) => Ok(String::new()),
        Some(JsonValue::Str(s)) => Ok(s.clone()),
        Some(JsonValue::Array(parts)) => {
            let mut out = Vec::new();
            for p in parts {
                match p {
                    JsonValue::Str(s) => out.push(s.clone()),
                    JsonValue::Object(_) => {
                        let t = p.get_str("type").unwrap_or("text");
                        if t == "text"
                            || t == "input_text"
                            || t == "output_text"
                            || p.contains_key("text")
                        {
                            let txt = p.get_str("text").ok_or_else(|| {
                                "content part is missing string 'text'".to_string()
                            })?;
                            out.push(txt.to_string());
                        } else if t == "refusal" {
                            // an assistant refusal part replayed from history: text-only, nothing to render (as before)
                        } else {
                            // image_url / input_image / input_audio / file / ...: no vision or audio encoder yet, so
                            // refuse (HTTP 400 unsupported_content) instead of answering without the input
                            return Err(unsupported_content_msg(t, p));
                        }
                    }
                    _ => return Err("content part must be an object or string".to_string()),
                }
            }
            Ok(out.join(""))
        }
        _ => Err("message content must be a string, array, or null".to_string()),
    }
}

/// Normalize a tools list (OpenAI or Anthropic style) into the template's `[{"name", "description", "parameters"}]`.
pub fn clean_tools(raw_tools: Option<&JsonValue>) -> Result<Option<Vec<JsonValue>>, String> {
    let tools_val = match raw_tools {
        None | Some(JsonValue::Null) => return Ok(None),
        Some(JsonValue::Str(s)) => {
            if s.trim().is_empty() {
                return Ok(None);
            }
            let parsed = JsonValue::parse(s)
                .map_err(|_| "tools: must be a list of tool definitions".to_string())?;
            return clean_tools(Some(&parsed));
        }
        Some(v) => v,
    };
    let arr = tools_val
        .as_array()
        .ok_or_else(|| "tools: must be a list of tool definitions".to_string())?;
    if arr.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let obj = if let Some(inner) = t.get("function") {
            if inner.is_object() {
                inner
            } else {
                t
            }
        } else {
            t
        };
        if !obj.is_object() {
            return Err("tool definition must be an object".to_string());
        }
        let name = obj
            .get_str("name")
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "tool definition is missing a non-empty 'name'".to_string())?;
        let desc = obj.get_str("description").unwrap_or("");
        let params_raw = obj.get("parameters").or_else(|| obj.get("input_schema"));
        let params = match params_raw {
            None | Some(JsonValue::Null) => JsonValue::empty_obj(),
            Some(JsonValue::Str(s)) => {
                if s.trim().is_empty() {
                    JsonValue::empty_obj()
                } else {
                    let p = JsonValue::parse(s).map_err(|_| {
                        format!("tool {name:?}: parameters must be a JSON Schema object")
                    })?;
                    if !p.is_object() {
                        return Err(format!(
                            "tool {name:?}: parameters must be a JSON Schema object"
                        ));
                    }
                    p
                }
            }
            Some(v) if v.is_object() => v.clone(),
            _ => {
                return Err(format!(
                    "tool {name:?}: parameters must be a JSON Schema object"
                ))
            }
        };
        out.push(JsonValue::obj(vec![
            ("name", JsonValue::from(name)),
            ("description", JsonValue::from(desc)),
            ("parameters", params),
        ]));
    }
    Ok(Some(out))
}

/// Normalize `tool_choice` into `("auto" | "none" | "required" | "function", Option<name>)`.
pub fn tool_choice_of(
    choice: Option<&JsonValue>,
) -> Result<(&'static str, Option<String>), String> {
    let c = match choice {
        None | Some(JsonValue::Null) => return Ok(("auto", None)),
        Some(v) => v,
    };
    if let Some(s) = c.as_str() {
        return match s {
            "auto" => Ok(("auto", None)),
            "none" => Ok(("none", None)),
            "required" | "any" => Ok(("required", None)),
            _ => Err(format!(
                "tool_choice: expected 'auto', 'none', or 'required', got {s:?}"
            )),
        };
    }
    if c.is_object() {
        let kind = c.get_str("type").unwrap_or("");
        match kind {
            "auto" => return Ok(("auto", None)),
            "none" => return Ok(("none", None)),
            "any" | "required" => return Ok(("required", None)),
            "function" | "tool" | "custom" => {
                let name = c
                    .get("function")
                    .and_then(|f| f.get_str("name"))
                    .or_else(|| c.get_str("name"))
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "tool_choice is missing a tool name".to_string())?;
                return Ok(("function", Some(name.to_string())));
            }
            _ => {}
        }
    }
    Err("invalid tool_choice".to_string())
}

/// Compute forced tool call opening if `tool_choice` requires a specific tool or any tool.
pub fn forced_call(
    choice: Option<&JsonValue>,
    tools: Option<&[JsonValue]>,
) -> Result<Option<String>, String> {
    forced_call_with_dialect(choice, tools, false)
}

/// Dialect-aware forced tool call opening (`nemochonk` uses `[TOOL_CALLS]name[ARGS]`).
pub fn forced_call_with_dialect(
    choice: Option<&JsonValue>,
    tools: Option<&[JsonValue]>,
    nemochonk: bool,
) -> Result<Option<String>, String> {
    let (mode, name) = tool_choice_of(choice)?;
    match mode {
        "auto" | "none" => Ok(None),
        "required" => {
            let list = tools.filter(|t| !t.is_empty()).ok_or_else(|| {
                "tool_choice requires a tool call, but the request has no tools".to_string()
            })?;
            if list.len() == 1 {
                let n = list[0].get_str("name").unwrap_or("");
                if nemochonk {
                    Ok(Some(format!("{MISTRAL_TOOL_OPEN}{n}{MISTRAL_ARGS_SEP}")))
                } else {
                    Ok(Some(format!("{TOOL_OPEN}\n{FUNC_OPEN}{n}>\n")))
                }
            } else if nemochonk {
                Ok(Some(MISTRAL_TOOL_OPEN.to_string()))
            } else {
                Ok(Some(format!("{TOOL_OPEN}\n{FUNC_OPEN}")))
            }
        }
        "function" => {
            let target = name.unwrap();
            let list = tools.unwrap_or(&[]);
            if !list
                .iter()
                .any(|t| t.get_str("name") == Some(target.as_str()))
            {
                return Err(format!("tool_choice names unknown tool {target:?}"));
            }
            if nemochonk {
                Ok(Some(format!(
                    "{MISTRAL_TOOL_OPEN}{target}{MISTRAL_ARGS_SEP}"
                )))
            } else {
                Ok(Some(format!("{TOOL_OPEN}\n{FUNC_OPEN}{target}>\n")))
            }
        }
        _ => Ok(None),
    }
}

pub type NormalizedMessages = (Vec<JsonValue>, Option<Vec<JsonValue>>, TemplateKwargs);

/// Convert OpenAI `/v1/chat/completions` request into normalized messages, tools, and template kwargs.
pub fn openai_to_messages(req: &JsonValue) -> Result<NormalizedMessages, String> {
    openai_to_messages_with_effort(req, None, false)
}

/// `vision_on` (the server has a vision encoder): picture content parts survive normalization as
/// `{"type":"image","source":…}` items instead of the 400 refusal; see `content_for_template`.
pub fn openai_to_messages_with_effort(
    req: &JsonValue,
    default_effort: Option<&str>,
    vision_on: bool,
) -> Result<NormalizedMessages, String> {
    openai_to_messages_with_dialect(req, default_effort, vision_on, TemplateDialect::Default)
}

pub fn openai_to_messages_with_dialect(
    req: &JsonValue,
    default_effort: Option<&str>,
    vision_on: bool,
    dialect: TemplateDialect,
) -> Result<NormalizedMessages, String> {
    if !req.is_object() {
        return Err("request body must be a JSON object".to_string());
    }
    let raw_msgs = req
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "messages: expected a non-empty list of messages".to_string())?;
    if raw_msgs.is_empty() {
        return Err("messages: expected a non-empty list of messages".to_string());
    }

    let mut sys_parts: Vec<String> = Vec::new();
    let mut rest_msgs: Vec<JsonValue> = Vec::new();

    for m in raw_msgs {
        if !m.is_object() {
            return Err("each message must be a JSON object".to_string());
        }
        let role = m
            .get_str("role")
            .ok_or_else(|| "message is missing 'role'".to_string())?;
        if role == "system" || role == "developer" {
            let content = content_for_template(m.get("content"), vision_on)?;
            if !content.is_str() {
                // a system message carrying a picture: the items cannot join the merged system
                // string, so it rides on as its own user turn (image markers survive intact)
                if !content
                    .as_str()
                    .map(|s| s.trim().is_empty())
                    .unwrap_or(false)
                {
                    rest_msgs.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("user")),
                        ("content", content),
                    ]));
                }
                continue;
            }
            let txt = content.as_str().unwrap_or("").to_string();
            if !txt.trim().is_empty() {
                if rest_msgs.is_empty() {
                    sys_parts.push(txt);
                } else {
                    rest_msgs.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("user")),
                        ("content", JsonValue::from(txt)),
                    ]));
                }
            }
            continue;
        }
        let content_txt = content_for_template(m.get("content"), vision_on)?;
        let mut msg = JsonValue::obj(vec![
            ("role", JsonValue::from(role)),
            ("content", content_txt.clone()),
        ]);
        if role == "tool" {
            if let Some(tcid) = m.get_str("tool_call_id") {
                if !tcid.is_empty() {
                    msg.insert("tool_call_id", JsonValue::from(tcid));
                }
            }
            if let Some(name) = m.get_str("name") {
                if !name.is_empty() {
                    msg.insert("name", JsonValue::from(name));
                }
            }
        }
        if role == "assistant" {
            if let Some(rc) = m
                .get_str("reasoning_content")
                .or_else(|| m.get_str("reasoning"))
            {
                msg.insert("reasoning_content", JsonValue::from(rc));
            }
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                let mut norm_calls = Vec::new();
                for tc in tcs {
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    let name = fn_obj
                        .get_str("name")
                        .ok_or_else(|| "tool_call is missing function.name".to_string())?;
                    let args_val = match fn_obj.get("arguments") {
                        None | Some(JsonValue::Null) => JsonValue::empty_obj(),
                        Some(JsonValue::Str(s)) => {
                            if s.trim().is_empty() {
                                JsonValue::empty_obj()
                            } else {
                                match JsonValue::parse(s) {
                                    Ok(v) if v.is_object() => v,
                                    _ => {
                                        JsonValue::obj(vec![("_raw", JsonValue::from(s.as_str()))])
                                    }
                                }
                            }
                        }
                        Some(v) if v.is_object() => v.clone(),
                        _ => {
                            return Err(
                                "tool_call arguments must be an object or JSON string".to_string()
                            )
                        }
                    };
                    let fn_entry = JsonValue::obj(vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", args_val.clone()),
                    ]);
                    let mut call_entries = vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", args_val),
                        ("function", fn_entry),
                    ];
                    if let Some(id) = tc.get_str("id") {
                        if !id.is_empty() {
                            call_entries.push(("id", JsonValue::from(id)));
                        }
                    }
                    norm_calls.push(JsonValue::obj(call_entries));
                }
                if !norm_calls.is_empty() {
                    msg.insert("tool_calls", JsonValue::Array(norm_calls));
                }
            } else if let Some(fc) = m.get("function_call") {
                if let Some(name) = fc.get_str("name") {
                    let args_val = fc
                        .get_str("arguments")
                        .and_then(|s| JsonValue::parse(s).ok())
                        .filter(|v| v.is_object())
                        .unwrap_or_else(JsonValue::empty_obj);
                    let fn_entry = JsonValue::obj(vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", args_val.clone()),
                    ]);
                    msg.insert(
                        "tool_calls",
                        JsonValue::Array(vec![JsonValue::obj(vec![
                            ("name", JsonValue::from(name)),
                            ("arguments", args_val),
                            ("function", fn_entry),
                        ])]),
                    );
                }
            }
            let content_str = content_txt.as_str().unwrap_or("");
            if content_str.trim_start().starts_with(THINK_OPEN)
                && content_str.contains(THINK_CLOSE)
                && !msg.contains_key("reasoning_content")
            {
                if let Some((before, after)) = content_str.split_once(THINK_CLOSE) {
                    let r = before
                        .trim_start()
                        .strip_prefix(THINK_OPEN)
                        .unwrap_or(before)
                        .trim();
                    msg.insert("reasoning_content", JsonValue::from(r));
                    msg.insert("content", JsonValue::from(after.trim_start()));
                }
            }
        }
        rest_msgs.push(msg);
    }

    let mut out = Vec::new();
    if !sys_parts.is_empty() {
        out.push(JsonValue::obj(vec![
            ("role", JsonValue::from("system")),
            ("content", JsonValue::from(sys_parts.join("\n\n"))),
        ]));
    }
    out.extend(rest_msgs);
    if out.is_empty() {
        return Err("messages: expected at least one message".to_string());
    }

    let tools = clean_tools(req.get("tools"))?;

    let mut kw = TemplateKwargs {
        enable_thinking: None,
        reasoning_effort: default_effort.map(|s| s.to_string()),
        preserve_thinking: None,
        add_generation_prompt: true,
    };

    if let Some(ctk) = req.get("chat_template_kwargs") {
        if let Some(et) = ctk.get_bool("enable_thinking") {
            kw.enable_thinking = Some(et);
        }
        if let Some(re) = ctk.get_str("reasoning_effort") {
            kw.reasoning_effort = Some(re.to_string());
        }
        if let Some(pt) = ctk.get_bool("preserve_thinking") {
            kw.preserve_thinking = Some(pt);
        }
    }
    if let Some(et) = req.get_bool("enable_thinking") {
        kw.enable_thinking = Some(et);
    }
    if let Some(thinking_obj) = req.get("thinking") {
        if let Some(t) = thinking_obj.get_str("type") {
            if t == "disabled" {
                kw.enable_thinking = Some(false);
            } else if t == "enabled" || t == "adaptive" {
                kw.enable_thinking = Some(true);
            }
        }
    }
    let effort = req
        .get_str("reasoning_effort")
        .or_else(|| req.get("reasoning").and_then(|r| r.get_str("effort")))
        .or_else(|| {
            req.get("chat_template_kwargs")
                .and_then(|c| c.get_str("reasoning_effort"))
        });
    if let Some(eff) = effort {
        let key = eff.trim().to_ascii_lowercase();
        match dialect {
            TemplateDialect::Qwen4 => match key.as_str() {
                "none" | "minimal" | "off" | "disabled" | "false" => {
                    kw.enable_thinking = Some(false);
                    kw.reasoning_effort = None;
                }
                "low" => {
                    kw.reasoning_effort = Some("low".to_string());
                }
                "medium" | "high" => {
                    kw.reasoning_effort = Some("high".to_string());
                }
                "xhigh" | "max" | "maximum" => {
                    kw.reasoning_effort = Some("xhigh".to_string());
                }
                _ => {
                    return Err(format!(
                        "Unexpected reasoning effort {eff}. Supported types are xhigh, high (default), low, and off."
                    ));
                }
            },
            TemplateDialect::Default => match eff {
                "none" | "minimal" | "off" | "disabled" => {
                    kw.enable_thinking = Some(false);
                    kw.reasoning_effort = None;
                }
                "high" => {
                    kw.reasoning_effort = Some("xhigh".to_string());
                }
                "xhigh" | "medium" | "low" => {
                    kw.reasoning_effort = Some(eff.to_string());
                }
                other => {
                    return Err(format!(
                        "Unexpected reasoning effort {other}. Supported types are xhigh (default), high, medium, low, and none."
                    ));
                }
            },
        }
    }
    if dialect == TemplateDialect::Qwen4 {
        kw = kw.normalized_for_qwen4();
    } else if kw.enable_thinking == Some(false) {
        kw.reasoning_effort = None;
    }

    Ok((out, tools, kw))
}

/// Convert Anthropic `/v1/messages` request into normalized messages, tools, and template kwargs.
pub fn anthropic_to_messages(
    req: &JsonValue,
    think_unasked: bool,
    vision_on: bool,
) -> Result<NormalizedMessages, String> {
    anthropic_to_messages_with_effort(req, think_unasked, None, vision_on)
}

pub fn anthropic_to_messages_with_effort(
    req: &JsonValue,
    think_unasked: bool,
    default_effort: Option<&str>,
    vision_on: bool,
) -> Result<NormalizedMessages, String> {
    anthropic_to_messages_with_dialect(
        req,
        think_unasked,
        default_effort,
        vision_on,
        TemplateDialect::Default,
    )
}

pub fn anthropic_to_messages_with_dialect(
    req: &JsonValue,
    think_unasked: bool,
    default_effort: Option<&str>,
    vision_on: bool,
    dialect: TemplateDialect,
) -> Result<NormalizedMessages, String> {
    if !req.is_object() {
        return Err("request body must be a JSON object".to_string());
    }
    let raw_msgs = req
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "messages: expected a non-empty list of messages".to_string())?;
    if raw_msgs.is_empty() {
        return Err("messages: expected a non-empty list of messages".to_string());
    }

    let mut out = Vec::new();
    if let Some(sys) = req.get("system") {
        let sys_text = text_of_content(Some(sys))?;
        if !sys_text.trim().is_empty() {
            out.push(JsonValue::obj(vec![
                ("role", JsonValue::from("system")),
                ("content", JsonValue::from(sys_text)),
            ]));
        }
    }

    for m in raw_msgs {
        if !m.is_object() {
            return Err("each message must be a JSON object".to_string());
        }
        let role = m
            .get_str("role")
            .ok_or_else(|| "message is missing 'role'".to_string())?;
        if role == "system" || role == "developer" {
            // Anthropic's own system prompt is the top-level `system`, but clients send system messages in `messages`
            // too: Claude Code puts its "# Environment" block there as messages[1], after the first user turn.  Passed
            // through, that is a system turn in the middle of the conversation, which Qwen's chat templates refuse
            // ("System message must be at the beginning.", a 400 for every such request).  The same rule as
            // openai_to_messages: before the first conversation turn the text joins the system prompt, after it the
            // message becomes a user turn, in its place.
            let txt = text_of_content(m.get("content"))?;
            if !txt.trim().is_empty() {
                if out.is_empty() {
                    out.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("system")),
                        ("content", JsonValue::from(txt)),
                    ]));
                } else if out.len() == 1 && out[0].get_str("role") == Some("system") {
                    let joined = format!("{}\n\n{}", out[0].get_str("content").unwrap_or(""), txt);
                    out[0].insert("content", JsonValue::from(joined));
                } else {
                    out.push(JsonValue::obj(vec![
                        ("role", JsonValue::from("user")),
                        ("content", JsonValue::from(txt)),
                    ]));
                }
            }
            continue;
        }
        let blocks = match m.get("content") {
            None | Some(JsonValue::Null) => Vec::new(),
            Some(JsonValue::Str(s)) => {
                vec![JsonValue::obj(vec![
                    ("type", JsonValue::from("text")),
                    ("text", JsonValue::from(s.as_str())),
                ])]
            }
            Some(JsonValue::Array(arr)) => arr.clone(),
            _ => return Err("message content must be a string or list of blocks".to_string()),
        };

        let mut text_parts: Vec<String> = Vec::new();
        let mut thinking_parts: Vec<String> = Vec::new();
        let mut calls: Vec<JsonValue> = Vec::new();
        let mut tool_results: Vec<(Option<String>, String)> = Vec::new();
        // blocks in order, as template items (text + pictures); used as content only if a picture
        // is present — text-only messages keep their flat string, as before
        let mut content_seq: Vec<JsonValue> = Vec::new();
        let mut has_image = false;

        for b in &blocks {
            if let Some(s) = b.as_str() {
                text_parts.push(s.to_string());
                content_seq.push(JsonValue::obj(vec![
                    ("type", JsonValue::from("text")),
                    ("text", JsonValue::from(s)),
                ]));
                continue;
            }
            if !b.is_object() {
                return Err("content block must be an object".to_string());
            }
            let btype = b.get_str("type").unwrap_or("text");
            match btype {
                "text" => {
                    let t = b
                        .get_str("text")
                        .ok_or_else(|| "text block is missing 'text'".to_string())?;
                    text_parts.push(t.to_string());
                    content_seq.push(JsonValue::obj(vec![
                        ("type", JsonValue::from("text")),
                        ("text", JsonValue::from(t)),
                    ]));
                }
                "thinking" => {
                    if let Some(th) = b.get_str("thinking") {
                        thinking_parts.push(th.to_string());
                    }
                }
                "tool_use" => {
                    let name = b
                        .get_str("name")
                        .ok_or_else(|| "tool_use block is missing 'name'".to_string())?;
                    let input = b.get("input").cloned().unwrap_or_else(JsonValue::empty_obj);
                    let fn_entry = JsonValue::obj(vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", input.clone()),
                    ]);
                    let mut call_entries = vec![
                        ("name", JsonValue::from(name)),
                        ("arguments", input),
                        ("function", fn_entry),
                    ];
                    if let Some(id) = b.get_str("id") {
                        if !id.is_empty() {
                            call_entries.push(("id", JsonValue::from(id)));
                        }
                    }
                    calls.push(JsonValue::obj(call_entries));
                }
                "tool_result" => {
                    let c = b.get("content");
                    let txt = match c {
                        None | Some(JsonValue::Null) => String::new(),
                        Some(JsonValue::Str(s)) => s.clone(),
                        Some(JsonValue::Array(_)) => text_of_content(c)?,
                        Some(other) => other.to_json_string(),
                    };
                    let tool_use_id = b
                        .get_str("tool_use_id")
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string);
                    tool_results.push((tool_use_id, txt));
                }
                "image" if vision_on => {
                    let src = image_source(b);
                    if src.is_empty() {
                        return Err("vision: the image block carries no source".to_string());
                    }
                    has_image = true;
                    content_seq.push(JsonValue::obj(vec![
                        ("type", JsonValue::from("image")),
                        ("source", JsonValue::from(src)),
                    ]));
                }
                "image" | "document" | "audio" | "video" | "file" => {
                    return Err(unsupported_content_msg(btype, b));
                }
                _ => {}
            }
        }

        for (tcid, tr) in tool_results {
            let mut msg = JsonValue::obj(vec![
                ("role", JsonValue::from("tool")),
                ("content", JsonValue::from(tr)),
            ]);
            if let Some(id) = tcid {
                msg.insert("tool_call_id", JsonValue::from(id));
            }
            out.push(msg);
        }

        if !text_parts.is_empty()
            || !thinking_parts.is_empty()
            || !calls.is_empty()
            || has_image
            || blocks.is_empty()
        {
            let mut msg = JsonValue::obj(vec![
                ("role", JsonValue::from(role)),
                (
                    "content",
                    if has_image {
                        JsonValue::Array(content_seq)
                    } else {
                        JsonValue::from(text_parts.join(""))
                    },
                ),
            ]);
            if !thinking_parts.is_empty() {
                msg.insert(
                    "reasoning_content",
                    JsonValue::from(thinking_parts.join("\n")),
                );
            }
            if !calls.is_empty() {
                msg.insert("tool_calls", JsonValue::Array(calls));
            }
            out.push(msg);
        }
    }

    let tools = clean_tools(req.get("tools"))?;
    let mut kw = TemplateKwargs {
        enable_thinking: None,
        reasoning_effort: default_effort.map(|s| s.to_string()),
        preserve_thinking: None,
        add_generation_prompt: true,
    };

    let ttype = req
        .get("thinking")
        .and_then(|t| t.get_str("type"))
        .unwrap_or(if think_unasked { "enabled" } else { "disabled" });
    if ttype == "disabled" {
        kw.enable_thinking = Some(false);
        kw.reasoning_effort = None;
    } else if let Some(eff) = req
        .get("output_config")
        .and_then(|o| o.get_str("effort"))
        .or_else(|| req.get_str("reasoning_effort"))
    {
        let key = eff.trim().to_ascii_lowercase();
        match dialect {
            TemplateDialect::Qwen4 => match key.as_str() {
                "none" | "minimal" | "off" | "disabled" | "false" => {
                    kw.enable_thinking = Some(false);
                    kw.reasoning_effort = None;
                }
                "max" | "maximum" | "xhigh" => {
                    kw.reasoning_effort = Some("xhigh".to_string());
                }
                "high" | "medium" => {
                    kw.reasoning_effort = Some("high".to_string());
                }
                "low" => {
                    kw.reasoning_effort = Some("low".to_string());
                }
                _ => {
                    return Err(format!("Unexpected reasoning effort {eff}"));
                }
            },
            TemplateDialect::Default => match eff {
                "none" | "minimal" | "off" | "disabled" => {
                    kw.enable_thinking = Some(false);
                    kw.reasoning_effort = None;
                }
                "max" | "xhigh" | "high" => {
                    kw.reasoning_effort = Some("xhigh".to_string());
                }
                "medium" | "low" => {
                    kw.reasoning_effort = Some(eff.to_string());
                }
                other => {
                    return Err(format!("Unexpected reasoning effort {other}"));
                }
            },
        }
    }
    if dialect == TemplateDialect::Qwen4 {
        kw = kw.normalized_for_qwen4();
    }

    Ok((out, tools, kw))
}

const MARK_OPEN: &str = "\x00STRATA_LIT_OPEN\x00";
const MARK_CLOSE: &str = "\x00STRATA_LIT_CLOSE\x00";

const TOOL_LITERAL_SPECIALS: &[&str] = &[
    "</tool_call>",
    "<tool_call>",
    "<tool_response>",
    "</tool_response>",
];

const TEMPLATE_SPECIALS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "</tool_call>",
    "<tool_call>",
    "<tool_response>",
    "</tool_response>",
];

/// Render chat messages and tools into a Qwen/Strata chat template prompt string
/// with sentinel markers around user/tool literal special tokens.
/// Wrap the template's special tokens found in user text so rendering cannot split them, and the
/// encoder can later lay them as literals (the `MARK_OPEN`/`MARK_CLOSE` sentinels).
fn mark_specials_from(s: &str, specials: &[&str]) -> String {
    let mut res = s.to_string();
    for &tok in specials {
        if res.contains(tok) {
            let replacement = format!("{MARK_OPEN}{tok}{MARK_CLOSE}");
            res = res.replace(tok, &replacement);
        }
    }
    res
}

fn mark_specials(s: &str) -> String {
    mark_specials_from(s, TEMPLATE_SPECIALS)
}

fn mark_assistant_specials(s: &str) -> String {
    let own: Vec<&str> = TEMPLATE_SPECIALS
        .iter()
        .copied()
        .filter(|t| !TOOL_LITERAL_SPECIALS.contains(t))
        .collect();
    mark_specials_from(s, &own)
}

/// Preserve an outer `<tool_response>...</tool_response>` wrapper on a `user`
/// turn (the template's `multi_step_tool` scan reads it as a tool result), while
/// mark-protecting any literal special tokens inside it (#2026).
fn mark_user_text(s: &str) -> String {
    const OPEN: &str = "<tool_response>";
    const CLOSE: &str = "</tool_response>";
    let body = s.trim();
    if body.len() >= OPEN.len() + CLOSE.len() && body.starts_with(OPEN) && body.ends_with(CLOSE) {
        if let (Some(i), Some(j)) = (s.find(OPEN), s.rfind(CLOSE)) {
            if i + OPEN.len() <= j {
                return format!(
                    "{}{OPEN}{}{CLOSE}{}",
                    mark_specials(&s[..i]),
                    mark_specials(&s[i + OPEN.len()..j]),
                    mark_specials(&s[j + CLOSE.len()..])
                );
            }
        }
    }
    mark_specials(s)
}

/// The renderer's view of a normalized message's content: text as mark-protected text; the
/// `{"type":"image"}` items vision intake produced render as the model's own
/// `<|vision_start|><|image_pad|><|vision_end|>` triple — inserted raw, not mark-wrapped, so the
/// pad encodes as the special token and `splice_image_ids` can find and expand it. (server.py left
/// this to a VL-aware jinja template; our fallback renderer writes the markers itself, and the
/// jinja path passes the item list to the template unchanged.)
fn content_for_render_with(m: &JsonValue, mark_fn: fn(&str) -> String) -> String {
    let mut out = String::new();
    match m.get("content") {
        Some(JsonValue::Str(s)) => out.push_str(&mark_fn(s)),
        Some(JsonValue::Array(items)) => {
            for item in items {
                if item.get_str("type") == Some("image") {
                    out.push_str(crate::tokenizer::VISION_START);
                    out.push_str(crate::tokenizer::IMAGE_PAD);
                    out.push_str(crate::tokenizer::VISION_END);
                } else if item.get_str("type") == Some("video") {
                    out.push_str(crate::tokenizer::VISION_START);
                    out.push_str(crate::tokenizer::VIDEO_PAD);
                    out.push_str(crate::tokenizer::VISION_END);
                } else if let Some(t) = item.get_str("text") {
                    out.push_str(&mark_fn(t));
                }
            }
        }
        Some(JsonValue::Null) | None => {}
        _ => {}
    }
    out
}

pub fn content_for_render(m: &JsonValue) -> String {
    content_for_render_with(m, mark_specials)
}

pub fn render_chat_prompt(
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    kwargs: &TemplateKwargs,
) -> String {
    if messages.is_empty() {
        return String::new();
    }

    let mark_str = mark_specials;

    let mut sys_count = 0usize;
    let mut merged_system = String::new();
    for (idx, m) in messages.iter().enumerate() {
        let role = m.get_str("role").unwrap_or("");
        if idx == sys_count && (role == "system" || role == "developer") {
            let content = content_for_render(m);
            let content = content.trim();
            if !content.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(content);
            }
            sys_count += 1;
        }
    }

    let mut reasoning_instructions = "";
    if kwargs.thinking_enabled() {
        let eff = kwargs.reasoning_effort.as_deref().unwrap_or("xhigh");
        let resolved = if eff == "high" { "xhigh" } else { eff };
        match resolved {
            "xhigh" => {
                reasoning_instructions = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
            }
            "low" => {
                reasoning_instructions = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
            }
            _ => {
                reasoning_instructions = "";
            }
        }
    }

    let mut out = String::with_capacity(512);
    if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tool_list {
            out.push('\n');
            out.push_str(&mark_str(&t.to_json_string()));
        }
        out.push_str("\n</tools>");
        out.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if !merged_system.is_empty() {
            out.push_str("\n\n");
            out.push_str(&merged_system);
        }
        out.push_str("<|im_end|>\n");
    } else if !merged_system.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str(&merged_system);
        out.push_str("<|im_end|>\n");
    } else if !reasoning_instructions.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(reasoning_instructions);
        out.push_str("<|im_end|>\n");
    }

    let mut last_query_index = messages.len().saturating_sub(1);
    for (idx, m) in messages.iter().enumerate().rev() {
        if m.get_str("role") == Some("user") {
            let c = m.get_str("content").unwrap_or("").trim();
            if !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>")) {
                last_query_index = idx;
                break;
            }
        }
    }

    for (idx, m) in messages.iter().enumerate().skip(sys_count) {
        let role = m.get_str("role").unwrap_or("");
        match role {
            "user" | "system" | "developer" => {
                let content = if role == "user" {
                    content_for_render_with(m, mark_user_text)
                } else {
                    content_for_render(m)
                };
                let content = content.trim();
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let content = content_for_render_with(m, mark_assistant_specials)
                    .trim()
                    .to_string();
                let rc =
                    mark_assistant_specials(m.get_str("reasoning_content").unwrap_or("").trim());
                let preserve = kwargs.preserve_thinking.unwrap_or(true) || idx > last_query_index;
                if preserve {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(&rc);
                    out.push_str("\n</think>\n\n");
                    out.push_str(&content);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(&content);
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for (tc_idx, tc) in tcs.iter().enumerate() {
                        let fn_obj = tc.get("function").unwrap_or(tc);
                        let name = fn_obj.get_str("name").unwrap_or("");
                        if tc_idx == 0 {
                            if !content.is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(name);
                        out.push_str(">\n");
                        if let Some(args) = fn_obj.get("arguments").and_then(|a| a.as_object()) {
                            for (k, v) in args {
                                out.push_str("<parameter=");
                                out.push_str(k);
                                out.push_str(">\n");
                                let val_str = match v {
                                    JsonValue::Str(s) => mark_assistant_specials(s),
                                    other => mark_assistant_specials(&other.to_json_string()),
                                };
                                out.push_str(&val_str);
                                out.push_str("\n</parameter>\n");
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let content = content_for_render(m).trim().to_string();
                let prev_role = if idx > sys_count {
                    messages.get(idx - 1).and_then(|p| p.get_str("role"))
                } else {
                    None
                };
                if prev_role != Some("tool") {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(&content);
                out.push_str("\n</tool_response>");
                let next_role = messages.get(idx + 1).and_then(|n| n.get_str("role"));
                if next_role != Some("tool") {
                    out.push_str("<|im_end|>\n");
                }
            }
            _ => {}
        }
    }

    if kwargs.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if kwargs.enable_thinking == Some(false) {
            out.push_str("<think>\n\n</think>\n\n");
        } else {
            out.push_str("<think>\n");
        }
    }

    out
}

/// Convert a `JsonValue` to `serde_json::Value` for `talus_text::ChatTemplate` rendering.
pub fn to_serde_value(val: &JsonValue) -> serde_json::Value {
    match val {
        JsonValue::Null => serde_json::Value::Null,
        JsonValue::Bool(b) => serde_json::Value::Bool(*b),
        JsonValue::Int(i) => serde_json::Value::Number((*i).into()),
        JsonValue::Float(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        JsonValue::Str(s) => serde_json::Value::String(s.clone()),
        JsonValue::Array(arr) => serde_json::Value::Array(arr.iter().map(to_serde_value).collect()),
        JsonValue::Object(entries) => {
            let mut map = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                map.insert(k.clone(), to_serde_value(v));
            }
            serde_json::Value::Object(map)
        }
    }
}

/// Split a rendered prompt into `(segment, is_plain_user_literal)` pairs so `ByteTokenizer::encode_with_plain`
/// encodes user-supplied `<think>` / `<|im_end|>` literals as plain UTF-8 bytes rather than special token IDs.
pub fn unmark_think_literals(rendered: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut rest = rendered;
    while let Some(open_pos) = rest.find(MARK_OPEN) {
        if open_pos > 0 {
            out.push((rest[..open_pos].to_string(), false));
        }
        let after_open = &rest[open_pos + MARK_OPEN.len()..];
        if let Some(close_pos) = after_open.find(MARK_CLOSE) {
            let lit = &after_open[..close_pos];
            out.push((lit.to_string(), true));
            rest = &after_open[close_pos + MARK_CLOSE.len()..];
        } else {
            out.push((after_open.to_string(), false));
            rest = "";
            break;
        }
    }
    if !rest.is_empty() {
        out.push((rest.to_string(), false));
    }
    out
}

fn schema_types(prop: Option<&JsonValue>) -> Vec<String> {
    let p = match prop {
        Some(v) if v.is_object() => v,
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    match p.get("type") {
        Some(JsonValue::Str(s)) => out.push(s.clone()),
        Some(JsonValue::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(s.to_string());
                }
            }
        }
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(arr) = p.get(key).and_then(|v| v.as_array()) {
            for sub in arr {
                out.extend(schema_types(Some(sub)));
            }
        }
    }
    out
}

pub fn coerce_param_value(raw: &str, prop_schema: Option<&JsonValue>) -> JsonValue {
    let want = schema_types(prop_schema);
    if want.iter().any(|t| t == "string")
        && !want.iter().any(|t| {
            matches!(
                t.as_str(),
                "integer" | "number" | "boolean" | "array" | "object"
            )
        })
    {
        return JsonValue::Str(raw.to_string());
    }
    let trimmed = raw.trim();
    if let Ok(parsed) = JsonValue::parse(trimmed) {
        let kind = match &parsed {
            JsonValue::Null => "null",
            JsonValue::Bool(_) => "boolean",
            JsonValue::Int(_) => "integer",
            JsonValue::Float(_) => "number",
            JsonValue::Str(_) => "string",
            JsonValue::Array(_) => "array",
            JsonValue::Object(_) => "object",
        };
        if want.is_empty()
            || want.iter().any(|t| t == kind)
            || (kind == "integer" && want.iter().any(|t| t == "number"))
        {
            return parsed;
        }
    }
    JsonValue::Str(raw.to_string())
}

/// Tool-call arguments: what `JsonValue::insert` does (a repeated name replaces the value and keeps its place), without
/// a scan per insert.
#[derive(Default)]
struct ArgsBuilder {
    entries: Vec<(String, JsonValue)>,
    index: std::collections::HashMap<String, usize>,
}

impl ArgsBuilder {
    fn insert(&mut self, key: String, val: JsonValue) {
        match self.index.get(&key) {
            Some(&i) => self.entries[i].1 = val,
            None => {
                self.index.insert(key.clone(), self.entries.len());
                self.entries.push((key, val));
            }
        }
    }

    fn finish(self) -> JsonValue {
        JsonValue::Object(self.entries)
    }
}

/// Parse the inner body of a `<tool_call>...</tool_call>` block.
/// Supports:
/// 1. Qwen XML `<function=NAME><parameter=K>V</parameter></function>`
/// 2. JSON `{"name": "NAME", "arguments": {...}}`
/// 3. GLM `<arg_key>` `NAME<arg_key>K</arg_key><arg_value>V</arg_value>`
pub fn parse_tool_call(body: &str, schemas: Option<&[JsonValue]>) -> Option<ToolCall> {
    parse_tool_call_inner(body, schemas, false)
}

/// A call cut short by the end of sequence, whose value or function closer is still missing: the
/// open body runs to the end of the text, so a truncated call reaches the client as a call rather
/// than as raw text. Only a natural stop should use this; on a budget stop the call is incomplete.
pub fn parse_truncated_tool_call(body: &str, schemas: Option<&[JsonValue]>) -> Option<ToolCall> {
    parse_tool_call_inner(body, schemas, true)
}

fn is_valid_tool_ident(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
}

/// Extract `(tool_name, body_after_open_tag)` for a Qwen XML tool call.
///
/// Accepts the standard `<function=NAME>...` opener, and as a bounded fallback inside
/// `<tool_call>...</tool_call>` accepts `< NAME>` / `<NAME>` (when the model dropped `function=`)
/// provided `NAME` is a declared tool (whenever `schemas` are given) and the body carries
/// `<parameter=`, `</function>`, `</NAME>`, or a valid hybrid JSON argument payload.
fn extract_qwen_xml_header<'a>(
    trimmed: &'a str,
    schemas: Option<&[JsonValue]>,
) -> Option<(&'a str, &'a str, bool)> {
    if let Some(fn_start) = trimmed.find(FUNC_OPEN) {
        let after_fn = &trimmed[fn_start + FUNC_OPEN.len()..];
        if let Some(gt_pos) = after_fn.find('>') {
            return Some((after_fn[..gt_pos].trim(), &after_fn[gt_pos + 1..], false));
        }
    }
    let after_lt = trimmed.strip_prefix('<')?;
    let gt_pos = after_lt.find('>')?;
    let name = after_lt[..gt_pos].trim();
    if !is_valid_tool_ident(name)
        || matches!(
            name,
            "function"
                | "parameter"
                | "tool_call"
                | "tool_response"
                | "think"
                | "arg_key"
                | "arg_value"
        )
    {
        return None;
    }
    if let Some(ts) = schemas {
        if !ts.iter().any(|t| t.get_str("name") == Some(name)) {
            return None;
        }
    }
    let rest = &after_lt[gt_pos + 1..];
    let has_xml_marker = rest.contains(FUNC_CLOSE)
        || rest.contains(PARA_OPEN)
        || rest.contains(&format!("</{name}>"));
    if !has_xml_marker {
        let props = schemas.and_then(|ts| {
            ts.iter()
                .find(|t| t.get_str("name") == Some(name))
                .and_then(|t| t.get("parameters"))
                .and_then(|p| p.get("properties"))
        });
        parse_hybrid_json_args(name, rest, schemas, props)?;
    }
    Some((name, rest, true))
}

/// Recover a hybrid `<function=NAME>` body where the model drifted from `<parameter=K>V</parameter>`
/// into a JSON-object argument payload such as `{...}`, `({...})`, `NAME({...})`, or `< NAME({...})`.
///
/// Strictly bounded: `name` must be a valid tool identifier (and match a declared tool when `schemas`
/// are supplied), and `body` must match one of those exact wrapper shapes around a single complete
/// JSON object with no surrounding prose.
fn parse_hybrid_json_args(
    name: &str,
    body: &str,
    schemas: Option<&[JsonValue]>,
    props: Option<&JsonValue>,
) -> Option<JsonValue> {
    if !is_valid_tool_ident(name) {
        return None;
    }
    if let Some(ts) = schemas {
        if !ts.iter().any(|t| t.get_str("name") == Some(name)) {
            return None;
        }
    }
    let s = body.trim();
    if s.is_empty() {
        return None;
    }
    let json_str = if s.starts_with('{') && s.ends_with('}') {
        s
    } else if let Some(inner) = s
        .strip_prefix('(')
        .and_then(|t| t.strip_suffix(')'))
        .map(str::trim)
        .filter(|t| t.starts_with('{') && t.ends_with('}'))
    {
        inner
    } else {
        let t = s.strip_prefix('<').map(str::trim_start).unwrap_or(s);
        let after_name = t.strip_prefix(name)?.trim_start();
        let after_name = after_name
            .strip_suffix(';')
            .or_else(|| after_name.strip_suffix('>'))
            .unwrap_or(after_name)
            .trim_end();
        let inner = after_name.strip_prefix('(')?.strip_suffix(')')?.trim();
        if !inner.starts_with('{') || !inner.ends_with('}') {
            return None;
        }
        inner
    };
    let obj = JsonValue::parse(json_str).ok()?;
    if !obj.is_object() {
        return None;
    }
    if let JsonValue::Object(ref entries) = obj {
        if entries.len() == 2 && obj.get_str("name") == Some(name) {
            for key in ["arguments", "parameters"] {
                let schema_has_key = props.and_then(|p| p.get(key)).is_some();
                if !schema_has_key {
                    if let Some(inner_args) = obj.get(key).filter(|v| v.is_object()) {
                        return Some(inner_args.clone());
                    }
                }
            }
        }
    }
    Some(obj)
}

fn parse_tool_call_inner(
    body: &str,
    schemas: Option<&[JsonValue]>,
    truncated: bool,
) -> Option<ToolCall> {
    let trimmed = body.trim();
    let get_schema_props = |fn_name: &str| -> Option<&JsonValue> {
        schemas?
            .iter()
            .find(|t| t.get_str("name") == Some(fn_name))
            .and_then(|t| t.get("parameters"))
            .and_then(|p| p.get("properties"))
    };

    // 1. Qwen XML: <function=NAME>...</function> (plus bounded < NAME> recovery inside <tool_call>)
    if let Some((raw_name, rest, recovered_header)) = extract_qwen_xml_header(trimmed, schemas) {
        let name = raw_name.to_string();
        let props = get_schema_props(&name);
        let alt_close = if recovered_header {
            Some(format!("</{name}>"))
        } else {
            None
        };
        // On a truncated call with no function closer, the open body runs to the end of
        // the text. A call may legitimately carry no parameters at all:
        // `<function=get_cwd>` awaiting its closer is a whole call, not a parse failure.
        let end_pos = if let Some(p) = rest
            .rfind(FUNC_CLOSE)
            .or_else(|| alt_close.as_deref().and_then(|c| rest.rfind(c)))
        {
            p
        } else {
            if !rest.contains(PARA_OPEN) {
                if let Some(args) = parse_hybrid_json_args(&name, rest, schemas, props) {
                    return Some(ToolCall {
                        id: format!("call_{}", next_hex_id(24)),
                        name,
                        arguments: args,
                    });
                }
            }
            if truncated {
                // On a truncated call the open body runs to the end of the text. A
                // parameter may have opened and lost its closer, but prose after a
                // bare name means the call was an example, not a call being decoded.
                if !rest.contains(PARA_OPEN) && !rest.chars().all(|c| matches!(c, '\n' | '\r')) {
                    return None;
                }
                rest.len()
            } else {
                return None;
            }
        };
        let inner = &rest[..end_pos];
        if !inner.contains(PARA_OPEN) && !inner.trim().is_empty() {
            if let Some(args) = parse_hybrid_json_args(&name, inner, schemas, props) {
                return Some(ToolCall {
                    id: format!("call_{}", next_hex_id(24)),
                    name,
                    arguments: args,
                });
            }
        }
        let mut args = ArgsBuilder::default();
        let mut cursor = inner;
        while let Some(p_start) = cursor.find(PARA_OPEN) {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let key = after_p[..p_gt].trim().to_string();
            let val_rest = &after_p[p_gt + 1..];
            // On a truncated call the open value runs to the end of the text.
            let p_end = match val_rest.find(PARA_CLOSE) {
                Some(q) => q,
                None if truncated => val_rest.len(),
                None => break,
            };
            let mut raw_val = &val_rest[..p_end];
            if let Some(s) = raw_val.strip_prefix("\r\n") {
                raw_val = s;
            } else if let Some(s) = raw_val.strip_prefix('\n') {
                raw_val = s;
            }
            if let Some(s) = raw_val.strip_suffix("\r\n") {
                raw_val = s;
            } else if let Some(s) = raw_val.strip_suffix('\n') {
                raw_val = s;
            }
            let prop_schema = props.and_then(|p| p.get(&key));
            args.insert(key, coerce_param_value(raw_val, prop_schema));
            let Some(rem) = val_rest.get(p_end + PARA_CLOSE.len()..) else {
                break;
            };
            cursor = rem;
        }
        return Some(ToolCall {
            id: format!("call_{}", next_hex_id(24)),
            name,
            arguments: args.finish(),
        });
    }

    // 1b. Hybrid XML <invoke name="NAME"><parameter name="K">V</parameter></invoke>
    if let Some(call) = parse_invoke_xml_calls(trimmed, schemas, truncated)
        .into_iter()
        .next()
    {
        return Some(call);
    }

    // 2. GLM <arg_key>: NAME<arg_key>K</arg_key><arg_value>V</arg_value>
    if !trimmed.starts_with('{') && !trimmed.starts_with('<') {
        let name_end = trimmed.find('<').unwrap_or(trimmed.len());
        let name = trimmed[..name_end].trim().to_string();
        if !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
        {
            let rest = &trimmed[name_end..];
            if rest.trim().is_empty() || rest.contains(ARG_KEY_OPEN) {
                let props = get_schema_props(&name);
                let mut args = ArgsBuilder::default();
                let mut cursor = rest;
                while let Some(k_start) = cursor.find(ARG_KEY_OPEN) {
                    let after_k = &cursor[k_start + ARG_KEY_OPEN.len()..];
                    let Some(k_end) = after_k.find(ARG_KEY_CLOSE) else {
                        break;
                    };
                    let key = after_k[..k_end].trim().to_string();
                    let after_k_close = &after_k[k_end + ARG_KEY_CLOSE.len()..];
                    let Some(v_start) = after_k_close.find(ARG_VAL_OPEN) else {
                        break;
                    };
                    let after_v = &after_k_close[v_start + ARG_VAL_OPEN.len()..];
                    // On a truncated call the open value runs to the end of the text.
                    let v_end = match after_v.find(ARG_VAL_CLOSE) {
                        Some(q) => q,
                        None if truncated => after_v.len(),
                        None => break,
                    };
                    let mut raw_val = &after_v[..v_end];
                    if let Some(s) = raw_val.strip_prefix("\r\n") {
                        raw_val = s;
                    } else if let Some(s) = raw_val.strip_prefix('\n') {
                        raw_val = s;
                    }
                    if let Some(s) = raw_val.strip_suffix("\r\n") {
                        raw_val = s;
                    } else if let Some(s) = raw_val.strip_suffix('\n') {
                        raw_val = s;
                    }
                    let prop_schema = props.and_then(|p| p.get(&key));
                    args.insert(key, coerce_param_value(raw_val, prop_schema));
                    let Some(rem) = after_v.get(v_end + ARG_VAL_CLOSE.len()..) else {
                        break;
                    };
                    cursor = rem;
                }
                return Some(ToolCall {
                    id: format!("call_{}", next_hex_id(24)),
                    name,
                    arguments: args.finish(),
                });
            }
        }
    }

    // 3. JSON tool call: {"name": "NAME", "arguments": {...}}
    if let Ok(obj) = JsonValue::parse(trimmed) {
        if let Some(name) = obj.get_str("name") {
            let args = match obj.get("arguments").or_else(|| obj.get("parameters")) {
                None | Some(JsonValue::Null) => JsonValue::empty_obj(),
                Some(JsonValue::Str(s)) => {
                    JsonValue::parse(s).unwrap_or_else(|_| JsonValue::empty_obj())
                }
                Some(v) if v.is_object() => v.clone(),
                _ => JsonValue::empty_obj(),
            };
            return Some(ToolCall {
                id: format!("call_{}", next_hex_id(24)),
                name: name.to_string(),
                arguments: args,
            });
        }
    }

    None
}

/// Last-resort rescue when a thinking turn hits natural EOS (`"stop"`) with no
/// answer or call dispatched because an open fence kept `thinking_opener` from
/// opening a trailing `<tool_call>` block at line start. Only fires when
/// nothing non-whitespace follows `</tool_call>` (or when truncated at EOS) and
/// the parsed tool name is declared in `schemas`.
pub fn rescue_tail_tool_call(
    events: &[Event],
    schemas: Option<&[JsonValue]>,
    strict_tool_names: bool,
) -> Option<ToolCall> {
    let tools = schemas.filter(|t| !t.is_empty());
    if strict_tool_names && tools.is_none() {
        return None;
    }
    let mut text = String::new();
    for ev in events {
        if ev.kind == EventKind::Reasoning {
            text.push_str(&ev.text);
        } else {
            text.clear();
        }
    }
    let tc_pos = text.rfind(TOOL_OPEN)?;
    let line_prefix = text[..tc_pos].rsplit('\n').next().unwrap_or("");
    if !line_prefix.trim().is_empty() {
        return None;
    }
    let after = &text[tc_pos + TOOL_OPEN.len()..];
    let (raw_call, closed) = match after.find(TOOL_CLOSE) {
        Some(end) => {
            if !after[end + TOOL_CLOSE.len()..].trim().is_empty() {
                return None;
            }
            (&after[..end], true)
        }
        None => (after, false),
    };
    let call = if closed {
        parse_tool_call(raw_call, tools)
    } else {
        parse_truncated_tool_call(raw_call, tools)
    }?;
    if let Some(declared) = tools {
        if !declared
            .iter()
            .any(|t| t.get_str("name") == Some(call.name.as_str()))
        {
            return None;
        }
    }
    Some(call)
}

/// Emit one rescued call as the usual start, arguments, and complete triple.
pub fn rescued_call_events(call: ToolCall) -> Vec<Event> {
    let start_call = ToolCall {
        id: call.id.clone(),
        name: call.name.clone(),
        arguments: JsonValue::empty_obj(),
    };
    let args_json = call.arguments.to_json_string();
    let mut out = vec![Event::tool_start(start_call.clone())];
    out.push(Event::tool_args(args_json, start_call));
    out.push(Event::tool_call(call));
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParserState {
    Reasoning,
    Content,
    Call,
    ReasoningCall,
}

/// The #1814 end: a quoted protocol marker (a closing think tag, a code delimiter) is what the
/// model was reaching for when the end of sequence came instead, stopping the turn inside the
/// thinking. Describes the end, repairs nothing: the caller reports it as metadata, and a reply
/// whose calls the rescue dispatched is answered and stays silent. Content state with no answer
/// is the same end from the other side: the model wrote the closer as ordinary text, the parser
/// took it as the marker, and nothing followed it.
/// A control token's text, in either registered shape: piped
/// (`<|im_end|>`) or plain angle tag (`<think>`, `</think>`). The
/// native tokenizer encodes such a token as one vocabulary id —
/// never as literal bytes — and a byte tokenizer decodes that id
/// back to exactly this shape; text that merely mentions a marker
/// carries the angle brackets apart from the tag body. Best-effort
/// by necessity: the byte tokenizer cannot tell the two apart.
pub fn looks_special(text: &str) -> bool {
    if text.starts_with("<|") && text.ends_with("|>") && text.len() >= 5 {
        return !text[2..text.len() - 2].contains("<|");
    }
    let Some(inner) = text.strip_prefix("<").and_then(|t| t.strip_suffix(">")) else {
        return false;
    };
    let inner = inner.strip_prefix("/").unwrap_or(inner);
    !inner.is_empty() && !inner.contains('<') && !inner.contains('>')
}

#[cfg(test)]
mod looks_special_tests {
    use super::looks_special as special;

    #[test]
    fn control_shape_is_recognised() {
        assert!(special("<|im_end|>"));
        assert!(special("<|endoftext|>"));
    }

    #[test]
    fn text_that_quotes_a_marker_is_not_one() {
        assert!(!special("see <|im_end|> here"));
        assert!(!special("<|im_end|"));
        assert!(!special("im_end|>"));
        assert!(!special(""));
    }

    #[test]
    fn doubled_markers_are_not_one_token() {
        assert!(!special("<|a|><|b|>"));
    }
}

pub fn ended_inside_thinking(
    thinking: bool,
    finish: &str,
    state: &ParserState,
    answered: bool,
    stopped_by_word: bool,
    aborted: bool,
) -> bool {
    thinking
        && finish == "stop"
        && matches!(state, ParserState::Reasoning | ParserState::Content)
        && !answered
        && !stopped_by_word
        && !aborted
}

#[cfg(test)]
mod ended_report_tests {
    use super::ended_inside_thinking as ended;
    use super::ParserState::{Call, Content, Reasoning};

    #[test]
    fn open_thought_ending_reports() {
        assert!(ended(true, "stop", &Reasoning, false, false, false));
        // the closer written as text, the parser flipped, nothing followed
        assert!(ended(true, "stop", &Content, false, false, false));
    }

    #[test]
    fn every_other_end_stays_silent() {
        assert!(!ended(true, "length", &Reasoning, false, false, false)); // the budget owns it
        assert!(!ended(true, "pool", &Reasoning, false, false, false)); // likewise the pool
        assert!(!ended(true, "stop", &Reasoning, true, false, false)); // an answer or call came
        assert!(!ended(true, "stop", &Call, false, false, false)); // the rescue owns that end
        assert!(!ended(true, "stop", &Content, false, true, false)); // a client stop word hit
        assert!(!ended(true, "stop", &Reasoning, false, false, true)); // the client left
        assert!(!ended(false, "stop", &Content, false, false, false)); // no thinking, no inside
    }
}

/// A longer `<function=...` with no `>` is not a tool's name.
const MAX_TOOL_NAME: usize = 256;
/// Maximum byte length of a DSML tag (`< | | | DSML | | | invoke name="...">`).
const MAX_DSML_TAG_LEN: usize = 512;
/// Maximum byte length of a DSML opener prefix held while waiting for its tag name/close.
const MAX_DSML_PREFIX_LEN: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
enum DsmlTagParse<'a> {
    Complete {
        is_close: bool,
        name: &'a str,
        attrs: &'a str,
        end: usize,
    },
    Incomplete {
        is_close: bool,
        name_prefix: Option<&'a str>,
    },
    NotDsml,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DsmlOpen {
    open_text: String,
    close_tag: &'static str,
    bare_invoke: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CallKind {
    Xml,
    Bare,
    Dsml(DsmlOpen),
    Mistral,
}

enum MistralScan {
    Incomplete,
    Complete(usize),
    Invalid(usize),
}

/// Scan the buffer right after `[TOOL_CALLS]` for `<name>[ARGS]{...}` (or zero-arg `<name>[ARGS]`
/// immediately followed by another `[TOOL_CALLS]`).
fn scan_mistral_call(buf: &str) -> MistralScan {
    let Some(sep) = buf.find(MISTRAL_ARGS_SEP) else {
        if let Some(nl) = buf.find('\n') {
            return MistralScan::Invalid(nl + 1);
        }
        if let Some(next_tc) = buf.find(MISTRAL_TOOL_OPEN) {
            return MistralScan::Invalid(next_tc);
        }
        return MistralScan::Incomplete;
    };
    let name = buf[..sep].trim();
    if name.is_empty() || name.contains('\n') || name.contains(MISTRAL_TOOL_OPEN) {
        return MistralScan::Invalid(sep + MISTRAL_ARGS_SEP.len());
    }
    let after_sep = sep + MISTRAL_ARGS_SEP.len();
    let rest = &buf[after_sep..];
    let ws_len = rest.len() - rest.trim_start().len();
    let val_start = after_sep + ws_len;
    if val_start >= buf.len() {
        return MistralScan::Incomplete;
    }
    let val = &buf[val_start..];
    if val.starts_with('{') {
        let mut depth = 0usize;
        let mut in_str = false;
        let mut esc = false;
        for (rel, b) in val.bytes().enumerate() {
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return MistralScan::Complete(val_start + rel + 1);
                    }
                }
                _ => {}
            }
        }
        return MistralScan::Incomplete;
    }
    if val.starts_with(MISTRAL_TOOL_OPEN) {
        return MistralScan::Complete(val_start);
    }
    if partial_suffix_len(val, &[MISTRAL_TOOL_OPEN]) == val.len() {
        return MistralScan::Incomplete;
    }
    MistralScan::Invalid(val_start)
}

/// Truncate a string safely for warning logs so large tool payloads don't flood stderr.
fn mistral_log_snippet(s: &str, max_chars: usize) -> String {
    let mut end = s.len();
    for (idx, (pos, _)) in s.char_indices().enumerate() {
        if idx == max_chars {
            end = pos;
            break;
        }
    }
    if end < s.len() {
        format!("{}...", &s[..end])
    } else {
        s.to_string()
    }
}

/// Narrowly repair malformed object keys in Mistral/NemoChonk tool-call JSON:
/// rewrites `(<ident>):` or bare `<ident>:` in object-key position to `"<ident>":`.
/// Only called after strict `JsonValue::parse` fails; never modifies string literals
/// or array elements.
fn repair_mistral_json_keys(args_str: &str) -> Option<String> {
    if !(args_str.starts_with('{') && args_str.ends_with('}')) {
        return None;
    }
    let bytes = args_str.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() + 8);
    // true = inside JSON object `{...}`, false = inside JSON array `[...]`.
    let mut stack: Vec<bool> = Vec::new();
    let mut expect_key = false;
    let mut in_str = false;
    let mut esc = false;
    let mut changed = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }

        if expect_key && stack.last() == Some(&true) {
            if b.is_ascii_whitespace() {
                out.push(b);
                i += 1;
                continue;
            }
            if b == b'(' {
                let id_start = i + 1;
                let mut j = id_start;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
                {
                    j += 1;
                }
                if j > id_start && j < bytes.len() && bytes[j] == b')' {
                    let mut k = j + 1;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k] == b':' {
                        out.push(b'"');
                        out.extend_from_slice(&bytes[id_start..j]);
                        out.push(b'"');
                        i = j + 1;
                        expect_key = false;
                        changed = true;
                        continue;
                    }
                }
            } else if b.is_ascii_alphabetic() || b == b'_' {
                let id_start = i;
                let mut j = id_start;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
                {
                    j += 1;
                }
                let mut k = j;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b':' {
                    out.push(b'"');
                    out.extend_from_slice(&bytes[id_start..j]);
                    out.push(b'"');
                    i = j;
                    expect_key = false;
                    changed = true;
                    continue;
                }
            } else if b == b'"' {
                expect_key = false;
            }
        }

        match b {
            b'"' => {
                in_str = true;
                out.push(b);
            }
            b'{' => {
                stack.push(true);
                expect_key = true;
                out.push(b);
            }
            b'}' => {
                stack.pop();
                expect_key = false;
                out.push(b);
            }
            b'[' => {
                stack.push(false);
                expect_key = false;
                out.push(b);
            }
            b']' => {
                stack.pop();
                expect_key = false;
                out.push(b);
            }
            b',' => {
                if stack.last() == Some(&true) {
                    expect_key = true;
                }
                out.push(b);
            }
            _ => {
                out.push(b);
            }
        }
        i += 1;
    }

    if changed {
        String::from_utf8(out).ok()
    } else {
        None
    }
}

/// Parse `<name>[ARGS]{...}` (or `<name>[CALL_ID]<id>[ARGS]{...}`, the body right after
/// `[TOOL_CALLS]`) into a [`ToolCall`].
fn parse_mistral_call(
    raw: &str,
    schemas: Option<&[JsonValue]>,
    strict: bool,
    allow_empty_args: bool,
) -> Option<ToolCall> {
    let sep = raw.find(MISTRAL_ARGS_SEP)?;
    let head = raw[..sep].trim();
    let (name, explicit_id) = match head.find("[CALL_ID]") {
        Some(pos) => {
            let n = head[..pos].trim();
            let cid = head[pos + "[CALL_ID]".len()..].trim();
            (n, (!cid.is_empty()).then(|| cid.to_string()))
        }
        None => (head, None),
    };
    if !is_valid_tool_ident(name) {
        return None;
    }
    if strict {
        if let Some(ts) = schemas {
            if !ts.iter().any(|t| t.get_str("name") == Some(name)) {
                return None;
            }
        }
    }
    let args_str = raw[sep + MISTRAL_ARGS_SEP.len()..].trim();
    let arguments = if args_str.is_empty() {
        if allow_empty_args {
            JsonValue::empty_obj()
        } else {
            return None;
        }
    } else {
        let obj = match JsonValue::parse(args_str) {
            Ok(v) => v,
            Err(_) => {
                let repaired = repair_mistral_json_keys(args_str)?;
                let v = JsonValue::parse(&repaired).ok()?;
                if !v.is_object() {
                    return None;
                }
                eprintln!(
                    "[talus-server] warning: repaired malformed Mistral tool-call JSON for `{name}`: {}",
                    mistral_log_snippet(args_str, 200)
                );
                v
            }
        };
        if !obj.is_object() {
            return None;
        }
        obj
    };
    Some(ToolCall {
        id: explicit_id.unwrap_or_else(|| format!("call_{}", next_hex_id(24))),
        name: name.to_string(),
        arguments,
    })
}

fn is_dsml_pipe(c: char) -> bool {
    c == '|' || c == '\u{ff5c}'
}

fn is_dsml_space(c: char) -> bool {
    c == ' ' || c == '\t'
}

fn parse_dsml_tag(s: &str) -> DsmlTagParse<'_> {
    if !s.starts_with('<') {
        return DsmlTagParse::NotDsml;
    }
    let mut pos = 1;
    let is_close = if s[pos..].starts_with('/') {
        pos += 1;
        true
    } else {
        false
    };
    while let Some(c) = s[pos..].chars().next() {
        if is_dsml_space(c) {
            pos += c.len_utf8();
        } else {
            break;
        }
    }
    let mut pipes_before = 0usize;
    while let Some(c) = s[pos..].chars().next() {
        if is_dsml_pipe(c) {
            pipes_before += 1;
            pos += c.len_utf8();
        } else if is_dsml_space(c) {
            pos += c.len_utf8();
        } else {
            break;
        }
    }
    if pos == s.len() {
        return if s.len() <= MAX_DSML_PREFIX_LEN {
            DsmlTagParse::Incomplete {
                is_close,
                name_prefix: None,
            }
        } else {
            DsmlTagParse::NotDsml
        };
    }
    if pipes_before == 0 {
        return DsmlTagParse::NotDsml;
    }
    let rem = &s[pos..];
    if rem.len() < 4 {
        return if "DSML".starts_with(rem) && s.len() <= MAX_DSML_PREFIX_LEN {
            DsmlTagParse::Incomplete {
                is_close,
                name_prefix: None,
            }
        } else {
            DsmlTagParse::NotDsml
        };
    }
    if !rem.starts_with("DSML") {
        return DsmlTagParse::NotDsml;
    }
    pos += 4;
    let mut pipes_after = 0usize;
    while let Some(c) = s[pos..].chars().next() {
        if is_dsml_pipe(c) {
            pipes_after += 1;
            pos += c.len_utf8();
        } else if is_dsml_space(c) {
            pos += c.len_utf8();
        } else {
            break;
        }
    }
    if pos == s.len() {
        return if s.len() <= MAX_DSML_PREFIX_LEN {
            DsmlTagParse::Incomplete {
                is_close,
                name_prefix: None,
            }
        } else {
            DsmlTagParse::NotDsml
        };
    }
    if pipes_after == 0 {
        return DsmlTagParse::NotDsml;
    }
    let name_start = pos;
    while let Some(c) = s[pos..].chars().next() {
        if c.is_ascii_alphanumeric() || c == '_' {
            pos += 1;
        } else {
            break;
        }
    }
    let name = &s[name_start..pos];
    if name.is_empty() {
        return DsmlTagParse::NotDsml;
    }
    if pos == s.len() {
        return if s.len() <= MAX_DSML_PREFIX_LEN {
            DsmlTagParse::Incomplete {
                is_close,
                name_prefix: Some(name),
            }
        } else {
            DsmlTagParse::NotDsml
        };
    }
    let next_c = s[pos..].chars().next().unwrap();
    if next_c == '>' {
        return DsmlTagParse::Complete {
            is_close,
            name,
            attrs: "",
            end: pos + 1,
        };
    }
    if !next_c.is_ascii_whitespace() {
        return DsmlTagParse::NotDsml;
    }
    let attrs_start = pos;
    let limit = s.len().min(MAX_DSML_TAG_LEN);
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (rel, c) in s[pos..limit].char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        if c == '"' || c == '\'' {
            quote = Some(c);
        } else if c == '>' {
            let end = pos + rel + 1;
            return DsmlTagParse::Complete {
                is_close,
                name,
                attrs: &s[attrs_start..pos + rel],
                end,
            };
        } else if c == '<' {
            return DsmlTagParse::NotDsml;
        }
    }
    if s.len() < MAX_DSML_TAG_LEN {
        DsmlTagParse::Incomplete {
            is_close,
            name_prefix: Some(name),
        }
    } else {
        DsmlTagParse::NotDsml
    }
}

fn dsml_partial_suffix_len(buf: &str) -> usize {
    let Some(pos) = buf.rfind('<') else {
        return 0;
    };
    if buf.len() - pos > MAX_DSML_TAG_LEN {
        return 0;
    }
    match parse_dsml_tag(&buf[pos..]) {
        DsmlTagParse::Incomplete {
            is_close: false,
            name_prefix,
        } => {
            if let Some(np) = name_prefix {
                if !("tool_calls".starts_with(np)
                    || "function_calls".starts_with(np)
                    || "invoke".starts_with(np))
                {
                    return 0;
                }
            }
            buf.len() - pos
        }
        _ => 0,
    }
}

fn parse_dsml_attr(attrs: &str, target: &str) -> Option<String> {
    let mut s = attrs.trim_start();
    while !s.is_empty() {
        let eq = s.find('=')?;
        let key_part = s[..eq].trim();
        let key = key_part.split_whitespace().last().unwrap_or("");
        let after_eq = s[eq + 1..].trim_start();
        let (val, rest) =
            if let Some(q) = after_eq.chars().next().filter(|c| matches!(c, '"' | '\'')) {
                let inner = &after_eq[q.len_utf8()..];
                let mut end = None;
                let mut escaped = false;
                for (idx, ch) in inner.char_indices() {
                    if escaped {
                        escaped = false;
                        continue;
                    }
                    if ch == '\\' {
                        escaped = true;
                        continue;
                    }
                    if ch == q {
                        end = Some(idx);
                        break;
                    }
                }
                let end_idx = end?;
                let raw = &inner[..end_idx];
                let unescaped = if raw.contains('\\') {
                    raw.replace("\\\"", "\"")
                        .replace("\\'", "'")
                        .replace("\\\\", "\\")
                } else {
                    raw.to_string()
                };
                (unescaped, &inner[end_idx + q.len_utf8()..])
            } else {
                let end_idx = after_eq.find(char::is_whitespace).unwrap_or(after_eq.len());
                (after_eq[..end_idx].to_string(), &after_eq[end_idx..])
            };
        if key == target {
            return Some(val);
        }
        s = rest.trim_start();
    }
    None
}

struct DsmlTagHit<'a> {
    start: usize,
    end: usize,
    is_close: bool,
    name: &'a str,
    attrs: &'a str,
}

fn find_next_dsml_tag(s: &str, mut from: usize) -> Option<DsmlTagHit<'_>> {
    while let Some(rel) = s[from..].find('<') {
        let pos = from + rel;
        match parse_dsml_tag(&s[pos..]) {
            DsmlTagParse::Complete {
                is_close,
                name,
                attrs,
                end,
            } => {
                return Some(DsmlTagHit {
                    start: pos,
                    end: pos + end,
                    is_close,
                    name,
                    attrs,
                });
            }
            _ => {
                from = pos + 1;
            }
        }
    }
    None
}

fn find_dsml_close_resuming(
    buf: &str,
    close_tag: &str,
    from: &mut usize,
) -> Option<(usize, usize)> {
    while let Some(rel) = buf[*from..].find('<') {
        let pos = *from + rel;
        match parse_dsml_tag(&buf[pos..]) {
            DsmlTagParse::Complete {
                is_close: true,
                name,
                end,
                ..
            } if name == close_tag
                || (matches!(close_tag, "tool_calls" | "function_calls")
                    && matches!(name, "tool_calls" | "function_calls")) =>
            {
                *from = pos + end;
                return Some((pos, pos + end));
            }
            DsmlTagParse::Incomplete { .. } => {
                *from = pos;
                return None;
            }
            _ => {
                *from = pos + 1;
            }
        }
    }
    *from = buf.len();
    None
}

fn strip_single_edge_newline(mut raw: &str) -> &str {
    if let Some(s) = raw.strip_prefix("\r\n") {
        raw = s;
    } else if let Some(s) = raw.strip_prefix('\n') {
        raw = s;
    }
    if let Some(s) = raw.strip_suffix("\r\n") {
        raw = s;
    } else if let Some(s) = raw.strip_suffix('\n') {
        raw = s;
    }
    raw
}

fn parse_dsml_invoke_params(
    invoke_body: &str,
    fn_name: &str,
    schemas: Option<&[JsonValue]>,
) -> (JsonValue, bool) {
    let props = schemas.and_then(|ts| {
        ts.iter()
            .find(|t| t.get_str("name") == Some(fn_name))
            .and_then(|t| t.get("parameters"))
            .and_then(|p| p.get("properties"))
    });
    let mut args = ArgsBuilder::default();
    let mut had_param = false;
    let mut cursor = 0usize;
    while let Some(tag) = find_next_dsml_tag(invoke_body, cursor) {
        if tag.is_close || tag.name != "parameter" {
            cursor = tag.end;
            continue;
        }
        had_param = true;
        let Some(key) = parse_dsml_attr(tag.attrs, "name").filter(|k| !k.is_empty()) else {
            cursor = tag.end;
            continue;
        };
        let mut val_scan = tag.end;
        let (val_end, next_cursor) = loop {
            match find_next_dsml_tag(invoke_body, val_scan) {
                Some(t) if t.is_close && t.name == "parameter" => break (t.start, t.end),
                Some(t) if !t.is_close && t.name == "parameter" => break (t.start, t.start),
                Some(t) => {
                    val_scan = t.end;
                }
                None => break (invoke_body.len(), invoke_body.len()),
            }
        };
        let raw_val = strip_single_edge_newline(&invoke_body[tag.end..val_end]);
        let prop_schema = props.and_then(|p| p.get(&key));
        args.insert(key, coerce_param_value(raw_val, prop_schema));
        cursor = next_cursor;
    }
    (args.finish(), had_param)
}

fn parse_dsml_tool_calls(
    body: &str,
    schemas: Option<&[JsonValue]>,
    truncated: bool,
    bare_invoke: Option<&str>,
) -> Vec<ToolCall> {
    if let Some(fn_name) = bare_invoke {
        if !truncated || !is_valid_tool_ident(fn_name) {
            return Vec::new();
        }
        let (arguments, had_param) = parse_dsml_invoke_params(body, fn_name, schemas);
        if !had_param && !body.trim().is_empty() {
            return Vec::new();
        }
        return vec![ToolCall {
            id: format!("call_{}", next_hex_id(24)),
            name: fn_name.to_string(),
            arguments,
        }];
    }

    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(tag) = find_next_dsml_tag(body, cursor) {
        if tag.is_close || tag.name != "invoke" {
            cursor = tag.end;
            continue;
        }
        let Some(fn_name) = parse_dsml_attr(tag.attrs, "name").filter(|n| is_valid_tool_ident(n))
        else {
            cursor = tag.end;
            continue;
        };
        let mut scan = tag.end;
        let mut found_end = None;
        while let Some(t) = find_next_dsml_tag(body, scan) {
            if t.is_close && t.name == "invoke" {
                found_end = Some((t.start, t.end, true));
                break;
            }
            if !t.is_close && t.name == "invoke" {
                found_end = Some((t.start, t.start, false));
                break;
            }
            scan = t.end;
        }
        let (invoke_end, next_cursor, invoke_closed) = match found_end {
            Some(v) => v,
            None => (body.len(), body.len(), false),
        };
        let invoke_body = &body[tag.end..invoke_end];
        if !invoke_closed && !truncated {
            cursor = next_cursor;
            continue;
        }
        let (arguments, had_param) = parse_dsml_invoke_params(invoke_body, &fn_name, schemas);
        if !invoke_closed && !had_param && !invoke_body.trim().is_empty() {
            cursor = next_cursor;
            continue;
        }
        out.push(ToolCall {
            id: format!("call_{}", next_hex_id(24)),
            name: fn_name,
            arguments,
        });
        cursor = next_cursor;
    }
    out
}

const INVOKE_OPEN: &str = "<invoke";
const INVOKE_CLOSE: &str = "</invoke>";
/// Maximum byte length of a bare `<invoke ...>` opener held while waiting for `>`.
const MAX_INVOKE_OPEN_LEN: usize = 128;

fn find_xml_tag_gt(s: &str) -> Option<usize> {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (i, ch) in s.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '>' => return Some(i),
            '<' if i > 0 => return None,
            _ => {}
        }
    }
    None
}

fn find_next_invoke_open(s: &str, mut from: usize) -> Option<(usize, usize, &str)> {
    while let Some(rel) = s[from..].find(INVOKE_OPEN) {
        let pos = from + rel;
        let after = &s[pos + INVOKE_OPEN.len()..];
        if after
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_whitespace())
        {
            if let Some(gt) = find_xml_tag_gt(&s[pos..]) {
                return Some((pos, pos + gt + 1, &s[pos + INVOKE_OPEN.len()..pos + gt]));
            }
        }
        from = pos + INVOKE_OPEN.len();
    }
    None
}

fn find_next_param_tag(s: &str, mut from: usize) -> Option<(usize, usize, bool, String)> {
    while let Some(rel) = s[from..].find('<') {
        let pos = from + rel;
        let tail = &s[pos..];
        if tail.starts_with(PARA_CLOSE) {
            return Some((pos, pos + PARA_CLOSE.len(), true, String::new()));
        }
        if let Some(after) = tail.strip_prefix("<parameter") {
            if let Some(after_eq) = after.strip_prefix('=') {
                if let Some(gt) = after_eq.find('>') {
                    let key = after_eq[..gt].trim().to_string();
                    let end = pos + "<parameter=".len() + gt + 1;
                    return Some((pos, end, false, key));
                }
            } else if after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_whitespace())
            {
                if let Some(gt) = find_xml_tag_gt(tail) {
                    let attrs = &tail["<parameter".len()..gt];
                    let key = parse_dsml_attr(attrs, "name").unwrap_or_default();
                    return Some((pos, pos + gt + 1, false, key));
                }
            }
        }
        from = pos + 1;
    }
    None
}

fn parse_invoke_params(
    invoke_body: &str,
    fn_name: &str,
    schemas: Option<&[JsonValue]>,
) -> (JsonValue, bool) {
    let props = schemas.and_then(|ts| {
        ts.iter()
            .find(|t| t.get_str("name") == Some(fn_name))
            .and_then(|t| t.get("parameters"))
            .and_then(|p| p.get("properties"))
    });
    let mut args = ArgsBuilder::default();
    let mut had_param = false;
    let mut cursor = 0usize;
    while let Some((_tag_start, tag_end, is_close, key)) = find_next_param_tag(invoke_body, cursor)
    {
        if is_close || key.is_empty() {
            cursor = tag_end;
            continue;
        }
        had_param = true;
        let (val_end, next_cursor) = match find_next_param_tag(invoke_body, tag_end) {
            Some((t_start, t_end, true, _)) => (t_start, t_end),
            Some((t_start, _, false, _)) => (t_start, t_start),
            None => (invoke_body.len(), invoke_body.len()),
        };
        let raw_val = strip_single_edge_newline(&invoke_body[tag_end..val_end]);
        let prop_schema = props.and_then(|p| p.get(&key));
        args.insert(key, coerce_param_value(raw_val, prop_schema));
        cursor = next_cursor;
    }
    (args.finish(), had_param)
}

fn parse_invoke_xml_calls(
    body: &str,
    schemas: Option<&[JsonValue]>,
    truncated: bool,
) -> Vec<ToolCall> {
    let trimmed = body.trim();
    if !trimmed
        .strip_prefix(INVOKE_OPEN)
        .is_some_and(|r| r.chars().next().is_some_and(|c| c.is_ascii_whitespace()))
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some((_open_start, open_end, attrs)) = find_next_invoke_open(trimmed, cursor) {
        let Some(fn_name) = parse_dsml_attr(attrs, "name").filter(|n| is_valid_tool_ident(n))
        else {
            cursor = open_end;
            continue;
        };
        if let Some(ts) = schemas {
            if !ts
                .iter()
                .any(|t| t.get_str("name") == Some(fn_name.as_str()))
            {
                cursor = open_end;
                continue;
            }
        }
        let close_pos = trimmed[open_end..].find(INVOKE_CLOSE).map(|r| open_end + r);
        let next_open = find_next_invoke_open(trimmed, open_end).map(|(s, _, _)| s);
        let (invoke_end, next_cursor, invoke_closed) = match (close_pos, next_open) {
            (Some(c), None) => (c, c + INVOKE_CLOSE.len(), true),
            (Some(c), Some(no)) if c < no => (c, c + INVOKE_CLOSE.len(), true),
            (_, Some(no)) if truncated => (no, no, false),
            (_, Some(no)) => {
                cursor = no;
                continue;
            }
            (None, None) if truncated => (trimmed.len(), trimmed.len(), false),
            (None, None) => break,
        };
        let invoke_body = &trimmed[open_end..invoke_end];
        let (mut arguments, had_param) = parse_invoke_params(invoke_body, &fn_name, schemas);
        if !had_param && !invoke_body.trim().is_empty() {
            if !invoke_closed {
                cursor = next_cursor;
                continue;
            }
            let props = schemas.and_then(|ts| {
                ts.iter()
                    .find(|t| t.get_str("name") == Some(fn_name.as_str()))
                    .and_then(|t| t.get("parameters"))
                    .and_then(|p| p.get("properties"))
            });
            let Some(hybrid) = parse_hybrid_json_args(&fn_name, invoke_body, schemas, props) else {
                cursor = next_cursor;
                continue;
            };
            arguments = hybrid;
        }
        out.push(ToolCall {
            id: format!("call_{}", next_hex_id(24)),
            name: fn_name,
            arguments,
        });
        cursor = next_cursor;
    }
    out
}

fn parse_xml_or_invoke_calls(
    body: &str,
    schemas: Option<&[JsonValue]>,
    truncated: bool,
) -> Vec<ToolCall> {
    let invoke_calls = parse_invoke_xml_calls(body, schemas, truncated);
    if !invoke_calls.is_empty() {
        return invoke_calls;
    }
    parse_tool_call_inner(body, schemas, truncated)
        .into_iter()
        .collect()
}

/// Whether `text` ends with a DSML closing tag (`</ | | | DSML | | | tool_calls>`, `</｜DSML｜invoke>`, ...).
pub fn ends_with_dsml_close(text: &str) -> bool {
    let trimmed = text.trim_end();
    let Some(lt) = trimmed.rfind('<') else {
        return false;
    };
    matches!(
        parse_dsml_tag(&trimmed[lt..]),
        DsmlTagParse::Complete {
            is_close: true,
            end,
            ..
        } if lt + end == trimmed.len()
    )
}

/// Incremental streaming parser for `<think>...</think>` and `<tool_call>...</tool_call>`.
pub struct OutputParser {
    pub state: ParserState,
    buf: String,
    lead: bool,
    tools: Option<Vec<JsonValue>>,
    has_tools: bool,
    /// `tool_call_recovery`: a bare `<function=`, or a call whose `</tool_call>` is missing, is the call.
    recover: bool,
    /// `reasoning_recovery`: a whole tool call left inside an unclosed `<think>` on a natural stop is the call.
    reasoning_rescue: bool,
    /// How the open call in `buf` was opened (`<tool_call>`, bare `<function=`, or DSML).
    call_kind: CallKind,
    /// Calls only for tools the request declared.
    strict: bool,
    /// `tool_call_recovery_tight`: a bare `<function=` opens a call only at the start of a line and outside code, a
    /// `<tool_call>` only outside code. `code` follows the text sent so far.
    tight: bool,
    /// When true, `</think>` transitions are driven by `end_thinking()` from
    /// token IDs rather than scanning decoded text for `THINK_CLOSE` (#1886).
    token_aware: bool,
    last_reasoning_char: Option<char>,
    code: CodeSpans,
    think_open: String,
    think_close: String,
    await_open: bool,
    pub rescued: usize,
    pub refused: usize,
    pub recovered_from_reasoning: bool,
    /// What has been read of the open call, so a piece only costs its own length.
    scan: CallScan,
}

/// Progress through the open call held in `OutputParser::buf`. The buffer only grows while a call is open, so nothing
/// before these offsets needs reading again; every other change to the buffer resets this.
#[derive(Default)]
struct CallScan {
    /// No `</tool_call>` starts before this offset.
    tool_close_from: usize,
    /// No `</function>` or `</invoke>` starts before this offset.
    func_close_from: usize,
    /// Byte offset right after the latest `</function>` or `</invoke>`, once seen.
    func_close_end: Option<usize>,
    /// What follows that closer is whitespace up to this offset.
    rest_from: usize,
    /// No newline follows that closer before this offset.
    newline_from: usize,
    newline: bool,
    /// No DSML block closer starts before this offset.
    dsml_close_from: usize,
    /// No `</...DSML...invoke>` starts before this offset (used when outer `</...DSML...tool_calls>` is missing).
    dsml_invoke_close_from: usize,
    /// Byte offset right after the latest `</...DSML...invoke>`, once seen.
    dsml_invoke_close_end: Option<usize>,
    /// What follows that `</...DSML...invoke>` is whitespace up to this offset.
    dsml_rest_from: usize,
    /// No newline follows that `</...DSML...invoke>` before this offset.
    dsml_newline_from: usize,
    dsml_newline: bool,
}

/// First `tag` at or after `*from`; moves `*from` to where the next search has to start. A tag split between pieces is
/// found because the last `tag.len() - 1` bytes stay in range.
fn find_resuming(buf: &str, tag: &str, from: &mut usize) -> Option<usize> {
    let hit = buf[*from..].find(tag).map(|i| *from + i);
    let keep = buf.len().saturating_sub(tag.len() - 1);
    *from = (*from).max(buf.floor_char_boundary(keep));
    hit
}

impl OutputParser {
    pub fn new(
        thinking: bool,
        tools: Option<Vec<JsonValue>>,
        _stream_tool_args: bool,
        recover: bool,
        strict_tool_names: bool,
    ) -> Self {
        // strict: a request that declared no tools gets no tool calls, whatever the answer's text looks like
        let has_tools = tools
            .as_ref()
            .map(|t| !t.is_empty())
            .unwrap_or(!strict_tool_names);
        Self {
            state: if thinking {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            buf: String::new(),
            lead: false,
            tools,
            has_tools,
            recover,
            reasoning_rescue: recover,
            call_kind: CallKind::Xml,
            strict: strict_tool_names,
            tight: false,
            token_aware: false,
            last_reasoning_char: None,
            code: CodeSpans::default(),
            think_open: THINK_OPEN.to_string(),
            think_close: THINK_CLOSE.to_string(),
            await_open: false,
            rescued: 0,
            refused: 0,
            recovered_from_reasoning: false,
            scan: CallScan::default(),
        }
    }

    fn recovered_dsml_end(&mut self) -> Option<usize> {
        let s = &mut self.scan;
        loop {
            let close_end = match s.dsml_invoke_close_end {
                Some(e) => e,
                None => {
                    let mut found = None;
                    while let Some(rel) = self.buf[s.dsml_invoke_close_from..].find('<') {
                        let pos = s.dsml_invoke_close_from + rel;
                        match parse_dsml_tag(&self.buf[pos..]) {
                            DsmlTagParse::Complete {
                                is_close: true,
                                name: "invoke",
                                end,
                                ..
                            } => {
                                let ce = pos + end;
                                s.dsml_invoke_close_from = ce;
                                s.dsml_invoke_close_end = Some(ce);
                                s.dsml_rest_from = ce;
                                s.dsml_newline_from = ce;
                                s.dsml_newline = false;
                                found = Some(ce);
                                break;
                            }
                            DsmlTagParse::Incomplete { .. } => {
                                s.dsml_invoke_close_from = pos;
                                return None;
                            }
                            _ => {
                                s.dsml_invoke_close_from = pos + 1;
                            }
                        }
                    }
                    match found {
                        Some(ce) => ce,
                        None => {
                            s.dsml_invoke_close_from = self.buf.len();
                            return None;
                        }
                    }
                }
            };
            let rest = self.buf[s.dsml_rest_from..].trim_start();
            s.dsml_rest_from = self.buf.len() - rest.len();
            if !s.dsml_newline {
                s.dsml_newline = self.buf.as_bytes()[s.dsml_newline_from..].contains(&b'\n');
                s.dsml_newline_from = self.buf.len();
            }
            if rest.is_empty() {
                return None;
            }
            if rest.starts_with('<') {
                match parse_dsml_tag(rest) {
                    DsmlTagParse::Incomplete { .. } => return None,
                    DsmlTagParse::Complete {
                        is_close: false,
                        name: "invoke",
                        end,
                        ..
                    } => {
                        s.dsml_invoke_close_end = None;
                        s.dsml_invoke_close_from = (self.buf.len() - rest.len()) + end;
                        continue;
                    }
                    DsmlTagParse::Complete {
                        is_close: true,
                        name: "tool_calls" | "function_calls",
                        ..
                    } => return None,
                    _ => {}
                }
            }
            return s.dsml_newline.then_some(close_end);
        }
    }

    fn dsml_opener_with_code(&self, allow_in_code: bool) -> Option<(usize, usize, DsmlOpen)> {
        let mut code = self.code;
        let mut from = 0;
        let mut seen = 0;
        while let Some(rel) = self.buf[from..].find('<') {
            let pos = from + rel;
            if let DsmlTagParse::Complete {
                is_close: false,
                name,
                attrs,
                end,
            } = parse_dsml_tag(&self.buf[pos..])
            {
                let candidate = match name {
                    "tool_calls" => Some(DsmlOpen {
                        open_text: self.buf[pos..pos + end].to_string(),
                        close_tag: "tool_calls",
                        bare_invoke: None,
                    }),
                    "function_calls" => Some(DsmlOpen {
                        open_text: self.buf[pos..pos + end].to_string(),
                        close_tag: "function_calls",
                        bare_invoke: None,
                    }),
                    "invoke" => {
                        if let Some(fn_name) =
                            parse_dsml_attr(attrs, "name").filter(|n| is_valid_tool_ident(n))
                        {
                            let declared = !self.strict
                                || self.tools.as_deref().is_some_and(|t| {
                                    t.iter()
                                        .any(|d| d.get_str("name") == Some(fn_name.as_str()))
                                });
                            if declared {
                                Some(DsmlOpen {
                                    open_text: self.buf[pos..pos + end].to_string(),
                                    close_tag: "invoke",
                                    bare_invoke: Some(fn_name),
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(open) = candidate {
                    if !allow_in_code {
                        code.push(&self.buf[seen..pos]);
                        seen = pos;
                        if code.in_code() {
                            from = pos + end;
                            continue;
                        }
                    }
                    return Some((pos, pos + end, open));
                }
            }
            from = pos + 1;
        }
        None
    }

    /// Does the `</function>` (or `</invoke>`) of the open call end it, without its `</tool_call>`? Returns where it ends.
    ///
    /// Only once something other than that closer follows it. Streamed, the newline before `</tool_call>` often arrives
    /// in an earlier piece than the closer; deciding on the newline alone ended the call early and sent the closer on as
    /// content. A call that ends the stream without its closer is still recovered by `finish_with_reason`.
    fn recovered_call_end(&mut self) -> Option<usize> {
        let s = &mut self.scan;
        let is_invoke = self.buf.trim_start().starts_with(INVOKE_OPEN);
        let close_tag = if is_invoke { INVOKE_CLOSE } else { FUNC_CLOSE };
        loop {
            let close_end = match s.func_close_end {
                Some(e) => e,
                None => {
                    let p = find_resuming(&self.buf, close_tag, &mut s.func_close_from)?;
                    let ce = p + close_tag.len();
                    s.func_close_end = Some(ce);
                    s.rest_from = ce;
                    s.newline_from = ce;
                    s.newline = false;
                    ce
                }
            };
            let rest = self.buf[s.rest_from..].trim_start();
            s.rest_from = self.buf.len() - rest.len();
            if !s.newline {
                s.newline = self.buf.as_bytes()[s.newline_from..].contains(&b'\n');
                s.newline_from = self.buf.len();
            }
            if rest.is_empty() {
                return None;
            }
            if is_invoke {
                if INVOKE_OPEN.starts_with(rest) {
                    return None;
                }
                if rest
                    .strip_prefix(INVOKE_OPEN)
                    .is_some_and(|r| r.chars().next().is_some_and(|c| c.is_ascii_whitespace()))
                {
                    s.func_close_end = None;
                    s.func_close_from = s.rest_from + INVOKE_OPEN.len();
                    continue;
                }
            }
            return (!TOOL_CLOSE.starts_with(rest) && s.newline).then_some(close_end);
        }
    }

    /// Where a bare `<function=` or `<invoke name="...">` opens a call: (position of a call, position still waiting for its name).
    /// Strict: only a declared tool's name opens one; any other is the text it is.
    fn bare_opener(&self) -> (Option<usize>, Option<usize>) {
        let mut code = self.code;
        let mut from = 0;
        let mut seen = 0;
        while let Some(i) = self.buf[from..].find('<') {
            let pos = from + i;
            let tail = &self.buf[pos..];
            if tail.starts_with(FUNC_OPEN) {
                if !self.strict && !self.tight {
                    return (Some(pos), None);
                }
                code.push(&self.buf[seen..pos]);
                seen = pos;
                if self.tight && !code.at_line_start_outside_code() {
                    from = pos + FUNC_OPEN.len();
                    continue;
                }
                let after = &self.buf[pos + FUNC_OPEN.len()..];
                match after.find('>') {
                    Some(gt) => {
                        let name = after[..gt].trim();
                        let declared = self
                            .tools
                            .as_deref()
                            .is_some_and(|t| t.iter().any(|d| d.get_str("name") == Some(name)));
                        if declared || !self.strict {
                            return (Some(pos), None);
                        }
                    }
                    None if after.len() <= MAX_TOOL_NAME => return (None, Some(pos)),
                    None => {}
                }
                from = pos + FUNC_OPEN.len();
                continue;
            }
            if let Some(after_inv) = tail.strip_prefix(INVOKE_OPEN) {
                code.push(&self.buf[seen..pos]);
                seen = pos;
                let allowed_pos = if self.tight {
                    code.at_line_start_outside_code()
                } else {
                    true
                };
                if !allowed_pos {
                    from = pos + INVOKE_OPEN.len();
                    continue;
                }
                if after_inv.is_empty() {
                    return (None, Some(pos));
                }
                if after_inv
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_whitespace())
                {
                    match find_xml_tag_gt(tail) {
                        Some(gt) => {
                            let attrs = &tail[INVOKE_OPEN.len()..gt];
                            if let Some(name) =
                                parse_dsml_attr(attrs, "name").filter(|n| is_valid_tool_ident(n))
                            {
                                let declared = self.tools.as_deref().is_some_and(|t| {
                                    t.iter().any(|d| d.get_str("name") == Some(name.as_str()))
                                });
                                if declared || !self.strict {
                                    return (Some(pos), None);
                                }
                            }
                        }
                        None if tail.len() <= MAX_INVOKE_OPEN_LEN && !tail.contains('\n') => {
                            return (None, Some(pos));
                        }
                        None => {}
                    }
                }
                from = pos + INVOKE_OPEN.len();
                continue;
            }
            from = pos + 1;
        }
        (None, None)
    }

    /// Where a `<tool_call>` opens a call. Tight: not inside code, where it is a quoted example.
    fn wrapped_opener(&self) -> Option<usize> {
        if !self.tight {
            return self.buf.find(TOOL_OPEN);
        }
        let mut code = self.code;
        let mut from = 0;
        let mut seen = 0;
        while let Some(i) = self.buf[from..].find(TOOL_OPEN) {
            let pos = from + i;
            code.push(&self.buf[seen..pos]);
            seen = pos;
            if !code.in_code() {
                return Some(pos);
            }
            from = pos + TOOL_OPEN.len();
        }
        None
    }

    /// Where a Mistral `[TOOL_CALLS]` opens a call. Respects code spans when `respect_code` is true.
    fn mistral_opener(&self, respect_code: bool) -> Option<usize> {
        if !respect_code {
            return self.buf.find(MISTRAL_TOOL_OPEN);
        }
        let mut code = self.code;
        let mut from = 0;
        let mut seen = 0;
        while let Some(i) = self.buf[from..].find(MISTRAL_TOOL_OPEN) {
            let pos = from + i;
            code.push(&self.buf[seen..pos]);
            seen = pos;
            if !code.in_code() {
                return Some(pos);
            }
            from = pos + MISTRAL_TOOL_OPEN.len();
        }
        None
    }

    /// Where a `<tool_call>` opens a call from inside the thinking region. A backticked
    /// example or fenced snippet never opens one: the opener's own code-span state is tested,
    /// not the emission position, since thinking prose typically precedes the opener within
    /// the buffer.
    fn thinking_opener(&self) -> Option<usize> {
        let mut code = self.code;
        let mut from = 0;
        let mut seen = 0;
        while let Some(i) = self.buf[from..].find(TOOL_OPEN) {
            let pos = from + i;
            code.push(&self.buf[seen..pos]);
            seen = pos;
            if !code.in_code() {
                return Some(pos);
            }
            from = pos + TOOL_OPEN.len();
        }
        None
    }

    /// Reasoning text emitted so far feeds `code` so streaming code spans
    /// stay accurate across piece boundaries for `thinking_opener` and `in_code`.
    fn sent_reasoning(&mut self, text: String) -> Event {
        self.code.push(&text);
        if let Some(ch) = text.chars().next_back() {
            self.last_reasoning_char = Some(ch);
        }
        Event::reasoning(text)
    }

    /// What follows a call starts a new line of the answer.
    fn call_ended(&mut self) {
        if self.tight {
            self.code.push("\n");
        }
    }

    /// The answer text sent on from here (only tight reads it).
    fn sent_content(&mut self, text: String) -> Event {
        if self.tight {
            self.code.push(&text);
        }
        Event::content(text)
    }

    /// Tighter tool-call recovery; see the field. Off by default.
    pub fn with_tight_recovery(mut self, on: bool) -> Self {
        self.tight = on;
        self
    }

    /// Set the reasoning rescue on its own (by default it follows `recover`).
    pub fn with_reasoning_rescue(mut self, on: bool) -> Self {
        self.reasoning_rescue = on;
        self
    }

    /// Drive thinking-close transitions by token identity via `end_thinking()`
    /// rather than text matching `</think>` (#1886).
    pub fn with_token_aware(mut self, on: bool) -> Self {
        self.token_aware = on;
        self
    }

    pub fn is_token_aware(&self) -> bool {
        self.token_aware
    }

    /// Consume the model's end-of-thinking special token by identity (#1886).
    /// Outside reasoning, its spelling is ordinary output text.
    pub fn end_thinking(&mut self) -> Vec<Event> {
        let mut out = self.feed("");
        match self.state {
            ParserState::Reasoning => {
                let mut rest = std::mem::take(&mut self.buf);
                if let Some(stripped) = rest.strip_prefix(self.think_open.as_str()) {
                    rest = stripped.to_string();
                }
                if !rest.is_empty() {
                    out.push(self.sent_reasoning(rest));
                }
                self.code = CodeSpans::default();
                self.lead = true;
                self.state = ParserState::Content;
            }
            ParserState::ReasoningCall => {
                match &self.call_kind {
                    CallKind::Mistral => {
                        let raw_call = std::mem::take(&mut self.buf);
                        self.scan = CallScan::default();
                        self.call_kind = CallKind::Xml;
                        let text = format!("{MISTRAL_TOOL_OPEN}{raw_call}");
                        if !text.is_empty() {
                            out.push(Event::reasoning(text));
                        }
                    }
                    CallKind::Dsml(dsml) => {
                        let dsml = dsml.clone();
                        let mut dummy = 0usize;
                        let has_close =
                            find_dsml_close_resuming(&self.buf, dsml.close_tag, &mut dummy)
                                .is_some();
                        if self.recover
                            && has_close
                            && !parse_dsml_tool_calls(
                                &self.buf,
                                self.tools.as_deref(),
                                false,
                                dsml.bare_invoke.as_deref(),
                            )
                            .is_empty()
                        {
                            return out;
                        }
                        let raw_call = std::mem::take(&mut self.buf);
                        self.scan = CallScan::default();
                        self.call_kind = CallKind::Xml;
                        let text = format!("{}{}", dsml.open_text, raw_call);
                        if !text.is_empty() {
                            out.push(Event::reasoning(text));
                        }
                    }
                    CallKind::Xml | CallKind::Bare => {
                        if self.recover
                            && (self.buf.contains(FUNC_CLOSE) || self.buf.contains(INVOKE_CLOSE))
                            && parse_tool_call(&self.buf, self.tools.as_deref()).is_some()
                        {
                            // Leave a valid call open for its </tool_call> or finish_with_reason.
                            return out;
                        }
                        let raw_call = std::mem::take(&mut self.buf);
                        self.scan = CallScan::default();
                        let is_bare = matches!(self.call_kind, CallKind::Bare);
                        self.call_kind = CallKind::Xml;
                        let open = if is_bare { "" } else { TOOL_OPEN };
                        let text = format!("{open}{raw_call}");
                        if !text.is_empty() {
                            out.push(Event::reasoning(text));
                        }
                    }
                }
                self.code = CodeSpans::default();
                self.lead = true;
                self.state = ParserState::Content;
            }
            ParserState::Content | ParserState::Call => {
                // `<|end_message|>` (Inkling-2 / Neutrino-2) terminates content messages too and
                // must never leak into user-visible content.
                if self.think_close != "<|end_message|>" {
                    let close = self.think_close.clone();
                    out.extend(self.feed(&close));
                }
            }
        }
        out
    }

    /// Fallback for non-token-aware streams (#537): whether `think_close` at
    /// `self.buf[i]` is quoted or inside an open code fence/inline code span.
    /// Returns `None` while waiting for the character after `think_close`.
    fn quoted_think_end(&self, i: usize) -> Option<bool> {
        let mut code_at = self.code;
        code_at.push(&self.buf[..i]);
        if code_at.in_fence() {
            return Some(true);
        }
        let after = &self.buf[i + self.think_close.len()..];
        let before = if i > 0 {
            self.buf[..i].chars().next_back()
        } else {
            self.last_reasoning_char
        };
        if let Some(q) = before.filter(|c| matches!(c, '"' | '\'' | '`')) {
            if q == '`' {
                if code_at.in_code() {
                    let first_after = after.chars().next()?;
                    return Some(!matches!(first_after, '\r' | '\n'));
                }
            } else {
                let mut chars_before = self.buf[..i].chars().rev();
                let prev_char = if i > 0 {
                    let _ = chars_before.next();
                    chars_before.next().or(self.last_reasoning_char)
                } else {
                    None
                };
                if !prev_char.is_some_and(|c| c.is_alphanumeric()) {
                    let first_after = after.chars().next()?;
                    return Some(!matches!(first_after, '\r' | '\n'));
                }
            }
        }
        Some(false)
    }

    /// Flip a committed thinking close back to the open channel (#1840):
    /// the closer arrives in the next prompt as written text, the model
    /// keeps writing, and the request's next EOS is the next verdict.
    pub fn reopen_reasoning(&mut self) {
        self.state = ParserState::Reasoning;
        self.lead = false;
    }

    /// The next emitted character falls inside a code fence or inline
    /// code: the fence state a written closer is measured against (#1886).
    pub fn in_code(&self) -> bool {
        let mut c = self.code;
        c.push(&self.buf);
        c.in_code()
    }

    /// The next emitted character falls inside an open fenced code block (` ``` ` or `~~~`).
    pub fn in_fence(&self) -> bool {
        let mut c = self.code;
        c.push(&self.buf);
        c.in_fence()
    }

    /// The next emitted character falls inside an inline backtick span opened on the current line.
    pub fn in_line_code(&self) -> bool {
        let mut c = self.code;
        c.push(&self.buf);
        c.in_line_code()
    }

    /// This model's thought-channel dialect; defaults are Qwen's `<think>`/`</think>`.
    /// When `tagged` is true, an armed stream starts as content and transitions into
    /// reasoning only when `open` arrives (Mistral 5 `[THINK]`/`[/THINK]`, Gemma 4).
    pub fn with_think_dialect(mut self, open: String, close: String, tagged: bool) -> Self {
        self.think_open = open;
        self.think_close = close;
        if tagged && self.state == ParserState::Reasoning {
            self.state = ParserState::Content;
            self.await_open = true;
        }
        self
    }

    /// Text fed but not emitted yet: a possible tag, or a tool call still being read.
    pub fn holds_text(&self) -> bool {
        !self.buf.is_empty()
    }

    pub fn feed(&mut self, piece: &str) -> Vec<Event> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        loop {
            match self.state {
                ParserState::Reasoning => {
                    // Strip leading open marker if model emitted it redundantly
                    if let Some(stripped) = self.buf.strip_prefix(self.think_open.as_str()) {
                        self.buf = stripped.to_string();
                    }
                    let think_pos = if self.token_aware {
                        None
                    } else {
                        self.buf.find(self.think_close.as_str())
                    };
                    // A call opened inside the thinking region is followed now rather than waited
                    // for: the end of sequence may beat a think closer. It continues the thinking
                    // rather than ending it, and a backticked example opens nothing; see
                    // thinking_opener. Never jump past an earlier `</think>`.
                    if self.has_tools && self.reasoning_rescue {
                        let tc_hit = self
                            .thinking_opener()
                            .filter(|&p| think_pos.is_none_or(|th| p < th));
                        let mistral_hit = self
                            .mistral_opener(true)
                            .filter(|&p| think_pos.is_none_or(|th| p < th));
                        let dsml_hit = if self.recover {
                            self.dsml_opener_with_code(false)
                                .filter(|(p, _, _)| think_pos.is_none_or(|th| *p < th))
                        } else {
                            None
                        };
                        let earliest = [
                            tc_hit.map(|p| (p, 0u8)),
                            dsml_hit.as_ref().map(|(p, _, _)| (*p, 1u8)),
                            mistral_hit.map(|p| (p, 2u8)),
                        ]
                        .into_iter()
                        .flatten()
                        .min_by_key(|&(p, _)| p);
                        match earliest {
                            Some((_, 1)) => {
                                if let Some((pos, end, open)) = dsml_hit {
                                    let text = self.buf[..pos].to_string();
                                    self.buf.drain(..end);
                                    self.scan = CallScan::default();
                                    self.call_kind = CallKind::Dsml(open);
                                    self.state = ParserState::ReasoningCall;
                                    if !text.is_empty() {
                                        out.push(self.sent_reasoning(text));
                                    }
                                    continue;
                                }
                            }
                            Some((pos, 2)) => {
                                let text = self.buf[..pos].to_string();
                                self.buf.drain(..pos + MISTRAL_TOOL_OPEN.len());
                                self.scan = CallScan::default();
                                self.call_kind = CallKind::Mistral;
                                self.state = ParserState::ReasoningCall;
                                if !text.is_empty() {
                                    out.push(self.sent_reasoning(text));
                                }
                                continue;
                            }
                            Some((pos, 0)) => {
                                let text = self.buf[..pos].to_string();
                                self.buf.drain(..pos + TOOL_OPEN.len());
                                self.scan = CallScan::default();
                                self.call_kind = CallKind::Xml;
                                self.state = ParserState::ReasoningCall;
                                if !text.is_empty() {
                                    out.push(self.sent_reasoning(text));
                                }
                                continue;
                            }
                            _ => {}
                        }
                    }
                    if let Some(pos) = think_pos {
                        match self.quoted_think_end(pos) {
                            None => {
                                if pos > 0 {
                                    let prefix = self.buf[..pos].to_string();
                                    self.buf.drain(..pos);
                                    out.push(self.sent_reasoning(prefix));
                                }
                                break;
                            }
                            Some(true) => {
                                let end_pos = pos + self.think_close.len();
                                let chunk = self.buf[..end_pos].to_string();
                                self.buf.drain(..end_pos);
                                out.push(self.sent_reasoning(chunk));
                                continue;
                            }
                            Some(false) => {
                                let before = self.buf[..pos].to_string();
                                self.buf.drain(..pos + self.think_close.len());
                                let clean = before
                                    .strip_prefix(self.think_open.as_str())
                                    .unwrap_or(&before);
                                if !clean.is_empty() {
                                    out.push(self.sent_reasoning(clean.to_string()));
                                }
                                self.code = CodeSpans::default();
                                self.lead = true;
                                self.state = ParserState::Content;
                                continue;
                            }
                        }
                    }
                    // The start of a `<tool_call>` is held just as the think closers are:
                    // flushing `<tool` out as prose would strand the opener's other half.
                    let mut hold_tags: Vec<&str> = if self.token_aware {
                        vec![self.think_open.as_str()]
                    } else {
                        vec![self.think_close.as_str(), self.think_open.as_str()]
                    };
                    if self.has_tools && self.reasoning_rescue {
                        hold_tags.push(TOOL_OPEN);
                        hold_tags.push(MISTRAL_TOOL_OPEN);
                    }
                    let mut hold = partial_suffix_len(&self.buf, &hold_tags);
                    if self.has_tools && self.reasoning_rescue && self.recover {
                        hold = hold.max(dsml_partial_suffix_len(&self.buf));
                    }
                    let emit_len = self.buf.len().saturating_sub(hold);
                    if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                        let text = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        out.push(self.sent_reasoning(text));
                    }
                    break;
                }
                ParserState::Content => {
                    if self.lead {
                        let trimmed = self.buf.trim_start_matches(['\r', '\n']).to_string();
                        self.buf = trimmed;
                        if self.buf.is_empty() {
                            break;
                        }
                        self.lead = false;
                    }
                    if self.await_open {
                        let think_pos = self.buf.find(self.think_open.as_str());
                        let tool_pos = if self.has_tools {
                            self.mistral_opener(self.tight)
                                .into_iter()
                                .chain(self.wrapped_opener())
                                .min()
                        } else {
                            None
                        };
                        if let Some(tp) = tool_pos {
                            if think_pos.is_none_or(|hp| tp < hp) {
                                self.await_open = false;
                                continue;
                            }
                        }
                        if let Some(pos) = think_pos {
                            if pos > 0 {
                                let head = self.buf[..pos].to_string();
                                out.push(self.sent_content(head));
                            }
                            self.buf.drain(..pos + self.think_open.len());
                            self.await_open = false;
                            self.state = ParserState::Reasoning;
                            continue;
                        }
                        let mut tags = vec![self.think_open.as_str()];
                        if self.has_tools {
                            tags.push(MISTRAL_TOOL_OPEN);
                            tags.push(TOOL_OPEN);
                        }
                        let hold = partial_suffix_len(&self.buf, &tags);
                        let emit_len = self.buf.len().saturating_sub(hold);
                        if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                            let text = self.buf[..emit_len].to_string();
                            self.buf.drain(..emit_len);
                            out.push(self.sent_content(text));
                        }
                        break;
                    }
                    // Check for <tool_call>, [TOOL_CALLS], DSML (< | | | DSML | | | tool_calls>), or (when recover is true) bare <function=
                    let tc_pos = if self.has_tools {
                        self.wrapped_opener()
                    } else {
                        None
                    };
                    let mistral_pos = if self.has_tools {
                        self.mistral_opener(self.tight)
                    } else {
                        None
                    };
                    let (bare_pos, bare_wait) = if self.has_tools && self.recover {
                        self.bare_opener()
                    } else {
                        (None, None)
                    };
                    let dsml_hit = if self.has_tools && self.recover {
                        self.dsml_opener_with_code(!self.tight)
                    } else {
                        None
                    };
                    let best_xml = match (tc_pos, bare_pos) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    let earliest = [
                        best_xml.map(|p| (p, 0u8)),
                        dsml_hit.as_ref().map(|(p, _, _)| (*p, 1u8)),
                        mistral_pos.map(|p| (p, 2u8)),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|&(p, _)| p);
                    match earliest {
                        Some((_, 1)) => {
                            if let Some((pos, end, open)) = dsml_hit {
                                if pos > 0 {
                                    let before = self.buf[..pos].to_string();
                                    let ev = self.sent_content(before);
                                    out.push(ev);
                                }
                                self.buf.drain(..end);
                                self.call_kind = CallKind::Dsml(open);
                                self.scan = CallScan::default();
                                self.state = ParserState::Call;
                                continue;
                            }
                        }
                        Some((pos, 2)) => {
                            if pos > 0 {
                                let before = self.buf[..pos].to_string();
                                let ev = self.sent_content(before);
                                out.push(ev);
                            }
                            self.buf.drain(..pos + MISTRAL_TOOL_OPEN.len());
                            self.call_kind = CallKind::Mistral;
                            self.scan = CallScan::default();
                            self.state = ParserState::Call;
                            continue;
                        }
                        Some((pos, 0)) => {
                            if pos > 0 {
                                let before = self.buf[..pos].to_string();
                                let ev = self.sent_content(before);
                                out.push(ev);
                            }
                            let is_tc = self.buf[pos..].starts_with(TOOL_OPEN);
                            let skip = if is_tc { TOOL_OPEN.len() } else { 0 };
                            self.buf.drain(..pos + skip);
                            self.call_kind = if is_tc { CallKind::Xml } else { CallKind::Bare };
                            self.scan = CallScan::default();
                            self.state = ParserState::Call;
                            continue;
                        }
                        _ => {}
                    }
                    if let Some(pos) = bare_wait {
                        // `<function=` whose name has not arrived yet: hold it, emit what comes before
                        if pos > 0 {
                            let before: String = self.buf.drain(..pos).collect();
                            let ev = self.sent_content(before);
                            out.push(ev);
                        }
                        break;
                    }
                    let mut guards = vec![TOOL_OPEN, MISTRAL_TOOL_OPEN];
                    if self.recover {
                        guards.push(FUNC_OPEN);
                        guards.push(INVOKE_OPEN);
                    }
                    let mut hold = if self.has_tools {
                        partial_suffix_len(&self.buf, &guards)
                    } else {
                        0
                    };
                    if self.has_tools && self.recover {
                        hold = hold.max(dsml_partial_suffix_len(&self.buf));
                    }
                    let emit_len = self.buf.len().saturating_sub(hold);
                    if emit_len > 0 && self.buf.is_char_boundary(emit_len) {
                        let text = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        let ev = self.sent_content(text);
                        out.push(ev);
                    }
                    break;
                }
                ParserState::Call | ParserState::ReasoningCall => {
                    // A call read from inside the thinking region returns to the thinking
                    // when it ends; only a call that starts in the answer leaves the answer
                    // behind.
                    let in_thinking = matches!(self.state, ParserState::ReasoningCall);
                    let back = if in_thinking {
                        ParserState::Reasoning
                    } else {
                        ParserState::Content
                    };
                    if matches!(self.call_kind, CallKind::Mistral) {
                        if in_thinking && !self.token_aware {
                            if let Some(th) = self.buf.find(self.think_close.as_str()) {
                                let args_before = self.buf[..th].contains(MISTRAL_ARGS_SEP);
                                if !args_before {
                                    let raw_call = self.buf[..th].to_string();
                                    self.buf.drain(..th + self.think_close.len());
                                    let text = format!("{MISTRAL_TOOL_OPEN}{raw_call}");
                                    if !text.is_empty() {
                                        out.push(Event::reasoning(text));
                                    }
                                    self.scan = CallScan::default();
                                    self.call_kind = CallKind::Xml;
                                    self.code = CodeSpans::default();
                                    self.lead = true;
                                    self.state = ParserState::Content;
                                    continue;
                                }
                            }
                        }
                        match scan_mistral_call(&self.buf) {
                            MistralScan::Complete(end_pos) => {
                                let raw_call = self.buf[..end_pos].to_string();
                                self.buf.drain(..end_pos);
                                if let Some(call) = parse_mistral_call(
                                    &raw_call,
                                    self.tools.as_deref(),
                                    self.strict,
                                    true,
                                ) {
                                    out.extend(rescued_call_events(call));
                                    if in_thinking {
                                        self.code.push("\n");
                                    } else {
                                        self.call_ended();
                                    }
                                } else {
                                    eprintln!(
                                        "[talus-server] warning: failed to parse Mistral tool call (emitting raw text): {}",
                                        mistral_log_snippet(&raw_call, 200)
                                    );
                                    let text = format!("{MISTRAL_TOOL_OPEN}{raw_call}");
                                    if in_thinking {
                                        out.push(self.sent_reasoning(text));
                                    } else {
                                        let ev = self.sent_content(text);
                                        out.push(ev);
                                    }
                                }
                                self.scan = CallScan::default();
                                self.call_kind = CallKind::Xml;
                                self.state = back;
                                continue;
                            }
                            MistralScan::Invalid(end_pos) => {
                                let raw_call = self.buf[..end_pos].to_string();
                                self.buf.drain(..end_pos);
                                let text = format!("{MISTRAL_TOOL_OPEN}{raw_call}");
                                if in_thinking {
                                    out.push(self.sent_reasoning(text));
                                } else {
                                    let ev = self.sent_content(text);
                                    out.push(ev);
                                }
                                self.scan = CallScan::default();
                                self.call_kind = CallKind::Xml;
                                self.state = back;
                                continue;
                            }
                            MistralScan::Incomplete => break,
                        }
                    }
                    if let CallKind::Dsml(dsml) = self.call_kind.clone() {
                        let dsml_close = find_dsml_close_resuming(
                            &self.buf,
                            dsml.close_tag,
                            &mut self.scan.dsml_close_from,
                        );
                        if in_thinking && !self.token_aware {
                            if let Some(th) = self.buf.find(self.think_close.as_str()) {
                                let has_invoke_after =
                                    find_next_dsml_tag(&self.buf, th + self.think_close.len())
                                        .is_some_and(|t| t.is_close && t.name == "invoke");
                                if dsml_close.is_none_or(|(c, _)| th < c) && !has_invoke_after {
                                    let raw_call = self.buf[..th].to_string();
                                    self.buf.drain(..th + self.think_close.len());
                                    let text = format!("{}{}", dsml.open_text, raw_call);
                                    if !text.is_empty() {
                                        out.push(Event::reasoning(text));
                                    }
                                    self.scan = CallScan::default();
                                    self.call_kind = CallKind::Xml;
                                    self.code = CodeSpans::default();
                                    self.lead = true;
                                    self.state = ParserState::Content;
                                    continue;
                                }
                            }
                        }
                        if let Some((end_pos, after_close)) = dsml_close {
                            let raw_call = self.buf[..end_pos].to_string();
                            let close_text = self.buf[end_pos..after_close].to_string();
                            self.buf.drain(..after_close);
                            let parsed = parse_dsml_tool_calls(
                                &raw_call,
                                self.tools.as_deref(),
                                dsml.bare_invoke.is_some(),
                                dsml.bare_invoke.as_deref(),
                            );
                            if !parsed.is_empty() {
                                for call in parsed {
                                    out.extend(rescued_call_events(call));
                                }
                                if in_thinking {
                                    self.code.push("\n");
                                } else {
                                    self.call_ended();
                                }
                            } else {
                                let text = format!("{}{}{}", dsml.open_text, raw_call, close_text);
                                if in_thinking {
                                    out.push(self.sent_reasoning(text));
                                } else {
                                    let ev = self.sent_content(text);
                                    out.push(ev);
                                }
                            }
                            self.scan = CallScan::default();
                            self.call_kind = CallKind::Xml;
                            self.state = back;
                            continue;
                        }
                        if self.recover && dsml.close_tag != "invoke" {
                            if let Some(end) = self.recovered_dsml_end() {
                                let raw_call = self.buf[..end].to_string();
                                self.buf.drain(..end);
                                let parsed = parse_dsml_tool_calls(
                                    &raw_call,
                                    self.tools.as_deref(),
                                    false,
                                    None,
                                );
                                if !parsed.is_empty() {
                                    for call in parsed {
                                        out.extend(rescued_call_events(call));
                                    }
                                    if in_thinking {
                                        self.code.push("\n");
                                    } else {
                                        self.call_ended();
                                    }
                                } else {
                                    let text = format!("{}{}", dsml.open_text, raw_call);
                                    if in_thinking {
                                        out.push(self.sent_reasoning(text));
                                    } else {
                                        let ev = self.sent_content(text);
                                        out.push(ev);
                                    }
                                }
                                self.scan = CallScan::default();
                                self.call_kind = CallKind::Xml;
                                self.state = back;
                                continue;
                            }
                        }
                        break;
                    }
                    let is_bare = matches!(self.call_kind, CallKind::Bare);
                    let tool_close =
                        find_resuming(&self.buf, TOOL_CLOSE, &mut self.scan.tool_close_from);
                    // The think closer outranks the call tag: a call example the model
                    // gave up on must not swallow the think closer and the answer
                    // behind it. A call body genuinely containing the think closer is
                    // the rarer text; the call keeps going.
                    if in_thinking && !self.token_aware {
                        if let Some(th) = self.buf.find(self.think_close.as_str()) {
                            // A function closer contains the think closer; while one is
                            // open, its tag outranks the lookalike inside it.
                            let fn_after = self.buf[th + self.think_close.len()..].find(FUNC_CLOSE);
                            if tool_close.is_none_or(|c| th < c) && fn_after.is_none() {
                                let raw_call = self.buf[..th].to_string();
                                self.buf.drain(..th + self.think_close.len());
                                let open = if is_bare { "" } else { TOOL_OPEN };
                                let text = format!("{open}{raw_call}");
                                if !text.is_empty() {
                                    out.push(Event::reasoning(text));
                                }
                                self.scan = CallScan::default();
                                self.call_kind = CallKind::Xml;
                                self.code = CodeSpans::default();
                                self.lead = true;
                                self.state = ParserState::Content;
                                continue;
                            }
                        }
                    }
                    if let Some(end_pos) = tool_close {
                        let raw_call = self.buf[..end_pos].to_string();
                        self.buf.drain(..end_pos + TOOL_CLOSE.len());
                        let parsed =
                            parse_xml_or_invoke_calls(&raw_call, self.tools.as_deref(), false);
                        if !parsed.is_empty() {
                            for call in parsed {
                                out.extend(rescued_call_events(call));
                            }
                            if in_thinking {
                                self.code.push("\n");
                            } else {
                                self.call_ended();
                            }
                        } else {
                            let open = if self.tight && is_bare { "" } else { TOOL_OPEN };
                            let text = format!("{open}{raw_call}{TOOL_CLOSE}");
                            if in_thinking {
                                out.push(self.sent_reasoning(text));
                            } else {
                                let ev = self.sent_content(text);
                                out.push(ev);
                            }
                        }
                        self.scan = CallScan::default();
                        self.call_kind = CallKind::Xml;
                        self.state = back;
                        continue;
                    }
                    if self.recover {
                        if let Some(end) = self.recovered_call_end() {
                            let raw_call = self.buf[..end].to_string();
                            self.buf.drain(..end);
                            let parsed =
                                parse_xml_or_invoke_calls(&raw_call, self.tools.as_deref(), false);
                            if !parsed.is_empty() {
                                for call in parsed {
                                    out.extend(rescued_call_events(call));
                                }
                                if in_thinking {
                                    self.code.push("\n");
                                } else {
                                    self.call_ended();
                                }
                            } else {
                                // not a call after all: the text it is (it used to vanish)
                                let open = if is_bare { "" } else { TOOL_OPEN };
                                let text = format!("{open}{raw_call}");
                                if in_thinking {
                                    out.push(self.sent_reasoning(text));
                                } else {
                                    let ev = self.sent_content(text);
                                    out.push(ev);
                                }
                            }
                            self.scan = CallScan::default();
                            self.call_kind = CallKind::Xml;
                            self.state = back;
                            continue;
                        }
                    }
                    break;
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Event> {
        self.finish_with_reason("stop")
    }

    pub fn finish_with_reason(&mut self, finish_reason: &str) -> Vec<Event> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            return out;
        }
        let leftover = std::mem::take(&mut self.buf);
        let call_kind = std::mem::replace(&mut self.call_kind, CallKind::Xml);
        self.scan = CallScan::default();
        // A call rescued on a natural stop is dispatched as a call. A budget stop (length or pool)
        // means the call was cut mid-body, and a partial call must not ride out as a whole one.
        let rescuable = !matches!(finish_reason, "length" | "pool");
        match self.state {
            ParserState::Reasoning => {
                // Rescue a tool call inside an unclosed <think> when the model stopped naturally.
                if rescuable && self.has_tools && self.reasoning_rescue {
                    if let Some(tc_pos) = leftover.find(TOOL_OPEN) {
                        let before = &leftover[..tc_pos];
                        let after = &leftover[tc_pos + TOOL_OPEN.len()..];
                        let (raw_call, closed) = match after.find(TOOL_CLOSE) {
                            Some(e) => (&after[..e], true),
                            None => (after, false),
                        };
                        let call = if closed {
                            parse_tool_call(raw_call, self.tools.as_deref())
                        } else {
                            parse_truncated_tool_call(raw_call, self.tools.as_deref())
                        };
                        if let Some(call) = call {
                            if !before.is_empty() {
                                out.push(Event::reasoning(before));
                            }
                            out.extend(rescued_call_events(call));
                            self.rescued += 1;
                            self.recovered_from_reasoning = true;
                            return out;
                        }
                    }
                    if let Some(mc_pos) = leftover.find(MISTRAL_TOOL_OPEN) {
                        let before = &leftover[..mc_pos];
                        let after = &leftover[mc_pos + MISTRAL_TOOL_OPEN.len()..];
                        if let Some(call) =
                            parse_mistral_call(after, self.tools.as_deref(), self.strict, true)
                        {
                            if !before.is_empty() {
                                out.push(Event::reasoning(before));
                            }
                            out.extend(rescued_call_events(call));
                            self.rescued += 1;
                            self.recovered_from_reasoning = true;
                            return out;
                        }
                    }
                    if self.recover {
                        if let Some(hit) = find_next_dsml_tag(&leftover, 0).filter(|t| {
                            !t.is_close
                                && matches!(t.name, "tool_calls" | "function_calls" | "invoke")
                        }) {
                            let before = &leftover[..hit.start];
                            let after = &leftover[hit.end..];
                            let bare_invoke = if hit.name == "invoke" {
                                parse_dsml_attr(hit.attrs, "name")
                            } else {
                                None
                            };
                            let close_tag = match hit.name {
                                "function_calls" => "function_calls",
                                "invoke" => "invoke",
                                _ => "tool_calls",
                            };
                            let mut dummy = 0usize;
                            let (raw_body, closed) =
                                match find_dsml_close_resuming(after, close_tag, &mut dummy) {
                                    Some((e, _)) => (&after[..e], true),
                                    None => (after, false),
                                };
                            let calls = parse_dsml_tool_calls(
                                raw_body,
                                self.tools.as_deref(),
                                !closed,
                                bare_invoke.as_deref(),
                            );
                            if !calls.is_empty() {
                                if !before.is_empty() {
                                    out.push(Event::reasoning(before));
                                }
                                for call in calls {
                                    out.extend(rescued_call_events(call));
                                }
                                self.rescued += 1;
                                self.recovered_from_reasoning = true;
                                return out;
                            }
                        }
                    }
                }
                out.push(Event::reasoning(leftover));
            }
            ParserState::Content => {
                out.push(Event::content(leftover));
            }
            ParserState::Call | ParserState::ReasoningCall => match call_kind {
                CallKind::Mistral => {
                    if let Some(call) =
                        parse_mistral_call(&leftover, self.tools.as_deref(), self.strict, rescuable)
                    {
                        out.extend(rescued_call_events(call));
                    } else {
                        eprintln!(
                            "[talus-server] warning: failed to parse trailing Mistral tool call (emitting raw text): {}",
                            mistral_log_snippet(&leftover, 200)
                        );
                        let text = format!("{MISTRAL_TOOL_OPEN}{leftover}");
                        if matches!(self.state, ParserState::ReasoningCall) {
                            out.push(Event::reasoning(text));
                        } else {
                            out.push(Event::content(text));
                        }
                    }
                }
                CallKind::Dsml(dsml) => {
                    let calls = parse_dsml_tool_calls(
                        &leftover,
                        self.tools.as_deref(),
                        rescuable,
                        dsml.bare_invoke.as_deref(),
                    );
                    if !calls.is_empty() {
                        for call in calls {
                            out.extend(rescued_call_events(call));
                        }
                    } else {
                        let text = format!("{}{}", dsml.open_text, leftover);
                        if matches!(self.state, ParserState::ReasoningCall) {
                            out.push(Event::reasoning(text));
                        } else {
                            out.push(Event::content(text));
                        }
                    }
                }
                CallKind::Xml | CallKind::Bare => {
                    let is_bare = matches!(call_kind, CallKind::Bare);
                    let calls =
                        parse_xml_or_invoke_calls(&leftover, self.tools.as_deref(), rescuable);
                    if !calls.is_empty() {
                        for call in calls {
                            out.extend(rescued_call_events(call));
                        }
                    } else {
                        let open = if self.tight && is_bare { "" } else { TOOL_OPEN };
                        let text = format!("{open}{leftover}");
                        // An abandoned call inside the thinking is thinking text, not an answer;
                        // only a call that started in the answer leaks out as one.
                        if matches!(self.state, ParserState::ReasoningCall) {
                            out.push(Event::reasoning(text));
                        } else {
                            out.push(Event::content(text));
                        }
                    }
                }
            },
        }
        out
    }
}

fn partial_suffix_len(s: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    for &tag in tags {
        let max_k = tag.len().saturating_sub(1).min(s.len());
        for k in (1..=max_k).rev() {
            let start = s.len() - k;
            if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
                if k > best {
                    best = k;
                }
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod incremental_call_tests {
    use super::*;

    /// (kind, text, call name and arguments), with neighbouring text joined; call ids are random.
    fn run(text: &str, step: usize, recover: bool) -> Vec<(EventKind, String, Option<String>)> {
        let tools = JsonValue::parse(r#"[{"name":"f"}]"#).unwrap();
        let tools = tools.as_array().map(|t| t.to_vec());
        let mut p = OutputParser::new(false, tools, true, recover, true);
        let mut evs = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let mut e = (i + step).min(text.len());
            while !text.is_char_boundary(e) {
                e += 1;
            }
            evs.extend(p.feed(&text[i..e]));
            i = e;
        }
        evs.extend(p.finish());
        let mut out: Vec<(EventKind, String, Option<String>)> = Vec::new();
        for ev in evs {
            let call = ev
                .call
                .as_ref()
                .map(|c| format!("{} {}", c.name, c.arguments.to_json_string()));
            match out.last_mut() {
                Some(last) if last.0 == ev.kind && call.is_none() && last.2.is_none() => {
                    last.1.push_str(&ev.text)
                }
                _ => out.push((ev.kind, ev.text, call)),
            }
        }
        out
    }

    #[test]
    fn pieces_and_whole_input_parse_the_same() {
        let long = "x y ".repeat(20_000);
        let cases = [
            "<tool_call><function=f><parameter=a>1</parameter></function></tool_call>after".to_string(),
            "<tool_call><function=f><parameter=a>é\u{2003}ü</parameter></function>\n</tool_call>more".to_string(),
            "a<tool_call><function=f></function>\u{2003}\n</tool_call><tool_call><function=f></function></tool_call>".to_string(),
            format!("<tool_call><function=f><parameter=a>{long}</parameter></function></tool_call>"),
            format!("<tool_call><function=f><parameter=a>{long}"),
            "<function=f></function>\n</tool_cal".to_string(),
            "<tool_call>not a call</tool_call>text".to_string(),
        ];
        for text in &cases {
            for recover in [false, true] {
                let whole = run(text, text.len().max(1), recover);
                for step in [1, 2, 3, 7, 64, 4096] {
                    assert_eq!(run(text, step, recover), whole, "step {step}, {:.60}", text);
                }
            }
        }
    }

    #[test]
    fn a_call_recovered_without_its_closer_ends_where_it_did() {
        // whatever the pieces, the call ends at its first `</function>` once text and a newline follow it
        for text in [
            "<tool_call><function=f></function>\nnext",
            "<tool_call><function=f></function>x\ny</function>\nz",
        ] {
            let got = run(text, 1, true);
            assert_eq!(run(text, 2, true), got);
            assert!(got.iter().any(|e| e.2.is_some()), "{text}: {got:?}");
        }
    }
}

#[cfg(test)]
mod content_part_tests {
    use super::*;

    fn parts(json: &str) -> JsonValue {
        JsonValue::parse(json).unwrap()
    }

    #[test]
    fn text_parts_unchanged() {
        let c = parts(
            r#"[{"type":"text","text":"Hello "},"there",{"type":"input_text","text":"!"},{"type":"refusal","refusal":"no"}]"#,
        );
        assert_eq!(text_of_content(Some(&c)).unwrap(), "Hello there!");
        let s = JsonValue::from("plain");
        assert_eq!(text_of_content(Some(&s)).unwrap(), "plain");
    }

    #[test]
    fn non_text_parts_are_refused() {
        for (json, kind) in [
            (
                r#"[{"type":"text","text":"what is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]"#,
                "image",
            ),
            (
                r#"[{"type":"input_image","image_url":"https://example.com/a.png"}]"#,
                "image",
            ),
            (
                r#"[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]"#,
                "image",
            ),
            (
                r#"[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]"#,
                "audio",
            ),
            (r#"[{"type":"file","file":{"file_id":"f1"}}]"#, "file"),
            (r#"[{"type":"hologram"}]"#, "non-text"),
        ] {
            let e = text_of_content(Some(&parts(json))).unwrap_err();
            assert_eq!(
                e,
                format!("{kind} input is not supported by this model"),
                "{json}"
            );
            assert_eq!(content_err_code(&e), Some("unsupported_content"));
        }
        assert_eq!(
            content_err_code("messages: expected a non-empty list of messages"),
            None
        );
    }

    #[test]
    fn anthropic_image_block_is_refused() {
        let req = parts(
            r#"{"max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"text","text":"describe"}]}]}"#,
        );
        let e = match anthropic_to_messages(&req, false, false) {
            Err(e) => e,
            Ok(_) => panic!("an Anthropic image block was accepted"),
        };
        assert_eq!(e, "image input is not supported by this model");
    }

    fn roles_and_contents(msgs: &[JsonValue]) -> Vec<(String, String)> {
        msgs.iter()
            .map(|m| {
                (
                    m.get_str("role").unwrap_or("").to_string(),
                    m.get_str("content").unwrap_or("").to_string(),
                )
            })
            .collect()
    }

    #[test]
    fn anthropic_system_message_after_the_first_turn_becomes_a_user_turn() {
        // Claude Code's shape: the top-level system, then the user's turn, then its "# Environment" block as a
        // system message.  No system turn may follow a conversation turn (Qwen's templates refuse it).
        let req = parts(
            r##"{"max_tokens":8,"system":[{"type":"text","text":"You are Claude Code."}],"messages":[
                {"role":"user","content":[{"type":"text","text":"fix the bug"}]},
                {"role":"system","content":"# Environment\nPlatform: linux"},
                {"role":"assistant","content":[{"type":"text","text":"ok"}]},
                {"role":"user","content":"thanks"}]}"##,
        );
        let (msgs, _, _) = anthropic_to_messages(&req, false, false).expect("accepted");
        let got = roles_and_contents(&msgs);
        let want: Vec<(String, String)> = [
            ("system", "You are Claude Code."),
            ("user", "fix the bug"),
            ("user", "# Environment\nPlatform: linux"),
            ("assistant", "ok"),
            ("user", "thanks"),
        ]
        .iter()
        .map(|(r, c)| (r.to_string(), c.to_string()))
        .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn anthropic_leading_system_messages_join_the_system_prompt() {
        // before any conversation turn: one system prompt, the top-level one first
        let req = parts(
            r#"{"max_tokens":8,"system":"top","messages":[
                {"role":"system","content":[{"type":"text","text":"first"}]},
                {"role":"developer","content":"second"},
                {"role":"system","content":"  "},
                {"role":"user","content":"hi"}]}"#,
        );
        let (msgs, _, _) = anthropic_to_messages(&req, false, false).expect("accepted");
        assert_eq!(
            roles_and_contents(&msgs),
            vec![
                ("system".to_string(), "top\n\nfirst\n\nsecond".to_string()),
                ("user".to_string(), "hi".to_string()),
            ]
        );
        // without a top-level system the first such message starts the system prompt
        let req = parts(
            r#"{"max_tokens":8,"messages":[{"role":"system","content":"only"},{"role":"user","content":"hi"}]}"#,
        );
        let (msgs, _, _) = anthropic_to_messages(&req, false, false).expect("accepted");
        assert_eq!(
            roles_and_contents(&msgs),
            vec![
                ("system".to_string(), "only".to_string()),
                ("user".to_string(), "hi".to_string()),
            ]
        );
    }

    #[test]
    fn anthropic_claude_code_request_renders_with_the_qwen_template() {
        // serve/chat_template.jinja (Qwen3.8-Flash-Next's) raises on a system message after the first turn
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .unwrap()
            .to_path_buf();
        let tpl = talus_text::ChatTemplate::from_file(repo_root.join("serve/chat_template.jinja"))
            .expect("template compiles");
        let req = parts(
            r##"{"max_tokens":8,"system":[{"type":"text","text":"You are Claude Code."}],
                "tools":[{"name":"Read","description":"read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}],
                "messages":[
                {"role":"user","content":[{"type":"text","text":"fix the bug"}]},
                {"role":"system","content":"# Environment\nPlatform: linux"},
                {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Read","input":{"path":"a.php"}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"<?php echo 1;"}]}]}"##,
        );
        let (msgs, tools, _) = anthropic_to_messages(&req, false, false).expect("accepted");
        let s_msgs: Vec<serde_json::Value> = msgs.iter().map(to_serde_value).collect();
        let s_tools: Option<Vec<serde_json::Value>> =
            tools.map(|ts| ts.iter().map(to_serde_value).collect());
        let rendered = tpl
            .render(&s_msgs, s_tools.as_deref(), true, None)
            .expect("the template accepts the conversation");
        let env = rendered
            .find("# Environment")
            .expect("the environment block is kept");
        assert!(
            rendered[..env].ends_with("<|im_start|>user\n"),
            "{rendered}"
        );
        assert!(rendered.find("fix the bug").unwrap() < env);
        assert_eq!(rendered.matches("<|im_start|>system").count(), 1);
    }
    fn one_tool() -> Option<Vec<JsonValue>> {
        let t = JsonValue::parse(r#"[{"name":"f"}]"#).unwrap();
        t.as_array().map(|a| a.to_vec())
    }
    #[test]
    fn eos_truncation_after_closed_think_rescues_the_call() {
        let mut p = OutputParser::new(true, one_tool(), true, true, true);
        let t = concat!("<tool", "_call>");
        let f = concat!("</function", ">");
        let body = format!("<function=shell><parameter=command>ls -la{f}");
        let mut evs = p.feed(&format!("Let us see.</think>{t}{body}"));
        evs.extend(p.finish_with_reason("stop"));
        let c = evs
            .iter()
            .find(|e| e.kind == EventKind::ToolCall)
            .expect("call")
            .call
            .clone();
        let c = c.unwrap();
        assert_eq!(c.name, "shell");
        assert_eq!(c.arguments.get_str("command"), Some("ls -la"));
    }

    #[test]
    fn eos_truncation_inside_open_think_rescues_the_call() {
        let mut p = OutputParser::new(true, one_tool(), true, true, true);
        let t = concat!("<tool", "_call>");
        let mut evs = p.feed(&format!(
            "Let us see.{t}<function=shell><parameter=command>ls -la"
        ));
        evs.extend(p.finish_with_reason("stop"));
        assert!(evs
            .iter()
            .any(|e| e.kind == EventKind::Reasoning && e.text.contains("Let us see")));
        let c = evs
            .iter()
            .find(|e| e.kind == EventKind::ToolCall)
            .expect("call")
            .call
            .clone()
            .unwrap();
        assert_eq!(c.name, "shell");
        assert_eq!(c.arguments.get_str("command"), Some("ls -la"));
    }

    #[test]
    fn budget_stop_leaves_truncated_call_as_text() {
        let mut p = OutputParser::new(true, one_tool(), true, true, true);
        let t = concat!("<tool", "_call>");
        let mut evs = p.feed(&format!(
            "Let us see.{t}<function=shell><parameter=command>x"
        ));
        evs.extend(p.finish_with_reason("length"));
        assert!(!evs.iter().any(|e| e.kind == EventKind::ToolCall));
        assert!(evs
            .iter()
            .any(|e| e.kind == EventKind::Reasoning && e.text.contains("Let us see")));
    }
}

#[cfg(test)]
mod stream_tool_call_tests {
    use super::*;

    const CALL: &str =
        "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>";

    /// Feed `pieces` one at a time to a parser with tool-call recovery on (the default), then finish.
    fn run(pieces: &[&str]) -> Vec<Event> {
        let mut p = OutputParser::new(false, None, false, true, false);
        let mut out = Vec::new();
        for piece in pieces {
            out.extend(p.feed(piece));
        }
        out.extend(p.finish());
        out
    }

    fn calls(events: &[Event]) -> Vec<&ToolCall> {
        events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.as_ref())
            .collect()
    }

    fn content(events: &[Event]) -> String {
        events
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect()
    }

    #[test]
    fn closer_streamed_after_the_newline_is_not_content() {
        // The model's own format, streamed as it decodes: the newline after `</function>` lands in an earlier
        // piece than `</tool_call>`.
        for pieces in [
            vec![CALL, "\n", "</tool_call>"],
            vec![CALL, "\n", "</tool", "_call>"],
        ] {
            let events = run(&pieces);
            let calls = calls(&events);
            assert_eq!(calls.len(), 1, "pieces {pieces:?}");
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arguments.get_str("path"), Some("a.txt"));
            assert_eq!(
                content(&events).trim(),
                "",
                "pieces {pieces:?} leaked content"
            );
        }
    }

    #[test]
    fn missing_closer_is_still_recovered_once_text_follows() {
        let events = run(&[CALL, "\n", "Done."]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events).trim(), "Done.");
    }

    #[test]
    fn missing_closer_is_still_recovered_at_the_end_of_the_stream() {
        let events = run(&[CALL, "\n"]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events).trim(), "");
    }

    #[test]
    fn closer_split_in_every_place() {
        for cut in 1..TOOL_CLOSE.len() {
            let (a, b) = TOOL_CLOSE.split_at(cut);
            let events = run(&[CALL, "\n", a, b]);
            assert_eq!(calls(&events).len(), 1, "cut {cut}");
            assert_eq!(content(&events).trim(), "", "cut {cut} leaked content");
        }
    }

    #[test]
    fn whitespace_after_function_at_the_end_of_the_stream() {
        for tail in ["\n", "\n\n", "  \n", "\n  \n\t"] {
            let events = run(&[CALL, tail]);
            assert_eq!(calls(&events).len(), 1, "tail {tail:?}");
            assert_eq!(content(&events).trim(), "", "tail {tail:?}");
        }
    }

    #[test]
    fn stream_cut_inside_the_closer_still_gives_the_call() {
        let events = run(&[CALL, "\n", "</tool"]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events).trim(), "");
    }

    #[test]
    fn text_starting_like_the_closer_is_kept() {
        let events = run(&[CALL, "\n", "</tool", "_x> done"]);
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(content(&events).trim(), "</tool_x> done");
    }

    #[test]
    fn several_calls_in_one_reply() {
        let second = CALL.replace("read", "write");
        // both closed, streamed with the newline apart from the closer
        let events = run(&[
            CALL,
            "\n",
            "</tool_call>",
            "\n",
            &second,
            "\n",
            "</tool_call>",
        ]);
        let c = calls(&events);
        assert_eq!(c.len(), 2);
        assert_eq!((c[0].name.as_str(), c[1].name.as_str()), ("read", "write"));
        assert_eq!(content(&events).trim(), "");
        // the first closer missing: the next call's opening recovers it, also split
        let events = run(&[
            CALL,
            "\n",
            "<",
            "tool_call>",
            &second[TOOL_OPEN.len()..],
            "\n",
            "</tool_call>",
        ]);
        let c = calls(&events);
        assert_eq!(c.len(), 2);
        assert_eq!(content(&events).trim(), "");
        // a bare <function= (no <tool_call>) after a missing closer
        let bare = second[TOOL_OPEN.len()..].trim_start().to_string();
        let events = run(&[CALL, "\n", &bare, "\n"]);
        assert_eq!(calls(&events).len(), 2);
        assert_eq!(content(&events).trim(), "");
    }

    #[test]
    fn thinking_on_gives_the_same_call() {
        for pieces in [
            vec![
                "<think>",
                "hm",
                "</think>",
                "\n",
                CALL,
                "\n",
                "</tool_call>",
            ],
            vec![
                "<think>", "hm", "</think>", "\n", CALL, "\n", "</tool", "_call>",
            ],
            vec!["<think>", "hm", "</think>", "\n", CALL, "\n"],
        ] {
            let mut p = OutputParser::new(true, None, false, true, false);
            let mut out = Vec::new();
            for piece in &pieces {
                out.extend(p.feed(piece));
            }
            out.extend(p.finish());
            assert_eq!(calls(&out).len(), 1, "pieces {pieces:?}");
            assert_eq!(content(&out).trim(), "", "pieces {pieces:?} leaked content");
            let thought: String = out
                .iter()
                .filter(|e| e.kind == EventKind::Reasoning)
                .map(|e| e.text.as_str())
                .collect();
            assert_eq!(thought, "hm");
        }
    }

    #[test]
    fn recovery_off_is_unchanged() {
        let mut p = OutputParser::new(false, None, false, false, false);
        let mut out = p.feed(CALL);
        out.extend(p.feed("\n"));
        out.extend(p.feed("</tool_call>"));
        out.extend(p.finish());
        assert_eq!(calls(&out).len(), 1);
        assert_eq!(content(&out).trim(), "");
    }

    const BARE: &str =
        "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n";

    #[test]
    fn bare_call_follows_tool_call_recovery_only() {
        let run = |recover: bool, rescue: bool, thinking: bool, text: &str| {
            let mut p = OutputParser::new(thinking, None, false, recover, false)
                .with_reasoning_rescue(rescue);
            let mut out = p.feed(text);
            out.extend(p.finish());
            out
        };
        // a bare call: only tool_call_recovery reads it, whatever reasoning_recovery says
        assert_eq!(calls(&run(true, false, false, BARE)).len(), 1);
        let off = run(false, true, false, BARE);
        assert_eq!(calls(&off).len(), 0);
        assert!(content(&off).contains("<function=get_weather>"));
    }

    /// An opened call ends the thinking region even when its own closer is what the end of
    /// sequence beat: the call still has to arrive, or the client sees a stop with no tool calls.
    #[test]
    fn call_inside_unclosed_reasoning_fires_the_call() {
        // The end of sequence beat the call's own closer: the call must still arrive, or the
        // client gets a stop with no tool calls. (An opened call is followed by nothing else.)
        let mut p = OutputParser::new(true, None, false, true, false);
        let mut out = p.feed("thinking <tool_call><function=f><parameter=a>1");
        out.extend(p.finish_with_reason("stop"));
        assert_eq!(calls(&out).len(), 1);
        // rescue off keeps the old streaming shape: thinking swallows the call as its own text
        let mut q = OutputParser::new(true, None, false, true, false).with_reasoning_rescue(false);
        let mut out2 = q.feed("thinking <tool_call><function=f><parameter=a>1");
        out2.extend(q.finish_with_reason("stop"));
        assert_eq!(calls(&out2).len(), 0);
    }

    #[test]
    fn missing_closer_needs_tool_call_recovery() {
        let text = format!("<tool_call>{BARE}more text");
        let mut on = OutputParser::new(false, None, false, true, false);
        let mut out = on.feed(&text);
        out.extend(on.finish());
        assert_eq!(calls(&out).len(), 1);
        assert_eq!(content(&out).trim(), "more text");
        // off: the wrapper stays open to the end of the stream
        let mut off = OutputParser::new(false, None, false, false, false);
        let events = off.feed(&text);
        assert_eq!(calls(&events).len(), 0);
    }

    #[test]
    fn recovered_form_that_does_not_parse_stays_text() {
        let mut p = OutputParser::new(false, None, false, true, false);
        let mut out = p.feed("<function=x>unterminated</parameter=></function>\nafter");
        out.extend(p.finish());
        let all = format!("{}{:?}", content(&out), calls(&out).len());
        assert!(all.contains("after"), "{all}");
    }

    fn declared(name: &str) -> Option<Vec<JsonValue>> {
        Some(vec![JsonValue::obj(vec![("name", JsonValue::from(name))])])
    }

    fn run_pieces(mut p: OutputParser, pieces: &[&str]) -> Vec<Event> {
        let mut out = Vec::new();
        for piece in pieces {
            out.extend(p.feed(piece));
        }
        out.extend(p.finish());
        out
    }

    /// What the parser did up to v0.1.4 (strict off): a `<function=` anywhere is a call, for any name, tools or not.
    #[test]
    fn loose_parser_invents_calls_from_answer_text() {
        let quote = "Use it like this:\n```\n<function=demo>\n</function>\nnext line\n```\n";
        let loose = run_pieces(OutputParser::new(false, None, false, true, false), &[quote]);
        assert_eq!(calls(&loose).len(), 1, "the quoted example became a call");
    }

    #[test]
    fn strict_no_tools_declared_means_no_calls() {
        let quote = "Use it like this:\n<function=demo>\n</function>\nand <tool_call><function=x></function></tool_call> too";
        let out = run_pieces(OutputParser::new(false, None, false, true, true), &[quote]);
        assert_eq!(calls(&out).len(), 0);
        assert_eq!(content(&out), quote);
        // also an empty list
        let out = run_pieces(
            OutputParser::new(false, Some(vec![]), false, true, true),
            &[quote],
        );
        assert_eq!(calls(&out).len(), 0);
    }

    #[test]
    fn strict_bare_call_needs_a_declared_name() {
        let text = "before\n<function=other>\n</function>\nafter";
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &[text],
        );
        assert_eq!(calls(&out).len(), 0);
        assert_eq!(content(&out), text);
        // the declared one, also with the opener split across pieces, and text before it kept
        let pieces = [
            "before\n<func",
            "tion=get_",
            "weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n",
        ];
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &pieces,
        );
        assert_eq!(calls(&out).len(), 1);
        assert_eq!(content(&out).trim(), "before");
        // an undeclared opener, then a declared one
        let text = "<function=other>x</function>\n<function=get_weather>\n</function>\n";
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &[text],
        );
        assert_eq!(calls(&out).len(), 1);
        assert!(content(&out).contains("<function=other>"));
        // a very long non-name does not hold the stream forever
        let long = format!("<function={}", "x".repeat(400));
        let mut p = OutputParser::new(false, declared("get_weather"), false, true, true);
        assert_eq!(content(&p.feed(&long)), long);
    }

    #[test]
    fn strict_wrapped_call_with_tools_declared_is_unchanged() {
        let text = "<tool_call>\n<function=anything>\n</function>\n</tool_call>";
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &[text],
        );
        assert_eq!(calls(&out).len(), 1);
    }

    /// Still open Wave 2b, gated): with the tool declared, a quoted example in code or mid-line is still a call.
    #[test]
    fn strict_declared_call_in_code_is_still_read() {
        let text = "Example:\n```\nfoo <function=get_weather>\n</function>\nbar\n```\n";
        let out = run_pieces(
            OutputParser::new(false, declared("get_weather"), false, true, true),
            &[text],
        );
        assert_eq!(calls(&out).len(), 1);
    }
}

#[cfg(test)]
mod tight_recovery_tests {
    use super::*;

    const WEATHER: &str =
        "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>";

    /// (reasoning and content text joined, call names), same at every chunk width.
    fn run(text: &str, tight: bool) -> (String, Vec<String>) {
        let tools = JsonValue::parse(r#"[{"name":"get_weather"}]"#).unwrap();
        let tools = tools.as_array().map(|t| t.to_vec());
        let mut seen = None;
        for width in [1, 2, 3, 7, text.len().max(1)] {
            let mut p = OutputParser::new(false, tools.clone(), true, true, true)
                .with_tight_recovery(tight);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < text.len() {
                let mut e = (i + width).min(text.len());
                while !text.is_char_boundary(e) {
                    e += 1;
                }
                evs.extend(p.feed(&text[i..e]));
                i = e;
            }
            evs.extend(p.finish());
            let content: String = evs
                .iter()
                .filter(|e| e.kind == EventKind::Content)
                .map(|e| e.text.as_str())
                .collect();
            let calls = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap().name.clone())
                .collect();
            let got = (content, calls);
            // newlines right after a call depend on the cut, with or without tight
            let same = |x: &(String, Vec<String>)| (x.0.replace('\n', ""), x.1.clone());
            if let Some(first) = &seen {
                assert_eq!(same(first), same(&got), "width {width}: {text}");
            }
            seen = Some(got);
        }
        seen.unwrap()
    }

    #[test]
    fn quoted_calls_stay_text() {
        for quote in [
            format!("Use it like this:\n```\n{WEATHER}\n```\nnext"),
            format!("Use it like this:\n~~~xml\n{WEATHER}\n~~~\n"),
            format!("Write `{WEATHER}` to call it."),
            format!("For example {WEATHER} and so on\nmore"),
            format!("```\n<tool_call>\n{WEATHER}\n</tool_call>\n```\n"),
            format!("Write `<tool_call>{WEATHER}</tool_call>` to call it."),
        ] {
            assert_eq!(run(&quote, true), (quote.clone(), vec![]), "{quote}");
            assert_eq!(
                run(&quote, false).1,
                vec!["get_weather"],
                "loose reads it: {quote}"
            );
        }
    }

    #[test]
    fn real_calls_are_still_calls() {
        for text in [
            format!("{WEATHER}\n"),
            format!("Checking.\n{WEATHER}\n"),
            format!("Checking.\n  {WEATHER}\nthen"),
            format!("```\ncode\n```\n{WEATHER}\n"),
            format!("a `b` c\n{WEATHER}\n"),
            format!("<tool_call>\n{WEATHER}\n</tool_call>"),
            format!("mid-line wrapped <tool_call>\n{WEATHER}\n</tool_call>"),
        ] {
            assert_eq!(run(&text, true).1, vec!["get_weather"], "{text}");
        }
        // the second of two: a finished call ends its line
        let two = format!("Now.<tool_call>\n{WEATHER}\n</tool_call>\n{WEATHER}\n");
        assert_eq!(run(&two, true).1, vec!["get_weather", "get_weather"]);
    }

    #[test]
    fn an_open_paragraph_of_backticks_keeps_a_call_out_until_it_ends() {
        let open = format!("a stray ` here\n{WEATHER}\n");
        assert!(run(&open, true).1.is_empty());
        let closed = format!("a stray ` here\n\n{WEATHER}\n");
        assert_eq!(run(&closed, true).1, vec!["get_weather"]);
    }

    #[test]
    fn a_bare_call_that_does_not_parse_is_its_own_text() {
        let text = "<function=get_weather>\nno end";
        assert_eq!(run(text, true), (text.to_string(), vec![]));
        assert_eq!(
            run(text, false).0,
            format!("<tool_call>{text}"),
            "the default path keeps its prefix"
        );
    }

    #[test]
    fn plain_text_is_the_same_either_way() {
        for text in [
            "plain answer",
            "a `b` c\n```\nd\n```\ne",
            "almost <function",
            "<tool_cal",
            "<function=",
            "é<function=x",
        ] {
            assert_eq!(run(text, true), run(text, false), "{text}");
        }
    }
}

pub const PARA_OPEN: &str = concat!("<paramet", "er=");
pub const PARA_CLOSE: &str = concat!("</paramet", "er>");

#[cfg(test)]
mod thinking_call_tests {
    use super::*;

    fn tool() -> Option<Vec<JsonValue>> {
        let t = JsonValue::parse(r#"[{"name":"f"}]"#).unwrap();
        t.as_array().map(|a| a.to_vec())
    }

    /// Feed `text` in pieces of exactly `step` bytes with the thinking region open, then
    /// end the turn naturally. A tag split across a piece boundary is the point.
    fn run(text: &str, step: usize) -> Vec<Event> {
        let mut p = OutputParser::new(true, tool(), false, true, false);
        let mut out = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let mut e = (i + step).min(text.len());
            while !text.is_char_boundary(e) {
                e += 1;
            }
            out.extend(p.feed(&text[i..e]));
            i = e;
        }
        out.extend(p.finish_with_reason("stop"));
        out
    }

    /// Events by kind with adjacent same-kind texts merged: chunked feeds differ only in
    /// where events split, so the equivalence tests compare against this view.
    fn kinds(events: &[Event]) -> Vec<(EventKind, String)> {
        let mut out: Vec<(EventKind, String)> = Vec::new();
        for e in events {
            match out.last_mut() {
                Some(last) if last.0 == e.kind && e.call.is_none() => last.1 += &e.text,
                _ => out.push((e.kind.clone(), e.text.clone())),
            }
        }
        out
    }

    #[test]
    fn a_split_opener_inside_thinking_still_opens_the_call() {
        let full = format!(
            "thinking {TOOL_OPEN}{FUNC_OPEN}f>{PARA_OPEN}a>1{PARA_CLOSE}{FUNC_CLOSE}\n{TOOL_CLOSE}\n tail{THINK_CLOSE} answer"
        );
        let whole = kinds(&run(&full, full.len()));
        assert_eq!(
            whole
                .iter()
                .filter(|(k, _)| *k == EventKind::ToolCall)
                .count(),
            1,
            "events {whole:?}"
        );
        for step in [1, 2, 3, 7] {
            let pieces = kinds(&run(&full, step));
            assert_eq!(pieces, whole, "step {step}");
        }
    }

    #[test]
    fn a_completed_call_in_thinking_hands_the_stream_back_to_the_thinking() {
        let full = format!(
            "hmm {TOOL_OPEN}{FUNC_OPEN}f>{PARA_OPEN}a>1{PARA_CLOSE}{FUNC_CLOSE}\n{TOOL_CLOSE}\n more thoughts{THINK_CLOSE} answer"
        );
        let evs = kinds(&run(&full, full.len()));
        assert_eq!(
            evs.iter()
                .filter(|(k, _)| *k == EventKind::ToolCall)
                .count(),
            1,
            "events {evs:?}"
        );
        let back = evs
            .iter()
            .rev()
            .find(|(k, _)| *k == EventKind::Content)
            .expect("answer");
        assert!(
            back.1.contains("answer") && !back.1.contains("more thoughts"),
            "events {evs:?}"
        );
        let reasoning: String = evs
            .iter()
            .filter(|(k, _)| *k == EventKind::Reasoning)
            .map(|(_, t)| t.as_str())
            .collect();
        assert!(reasoning.contains("more thoughts"), "events {evs:?}");
    }

    #[test]
    fn a_given_up_call_releases_the_think_closer() {
        let text = format!("note {TOOL_OPEN}bare shape{THINK_CLOSE}answer");
        let evs = kinds(&run(&text, text.len()));
        let last = evs.last().expect("events");
        assert_eq!(last.0, EventKind::Content);
        assert!(
            last.1.contains("answer") && !last.1.contains("note"),
            "events {evs:?}"
        );
        let all: String = evs.iter().map(|(_, t)| t.as_str()).collect();
        assert!(
            all.contains("bare shape") && all.contains(TOOL_OPEN),
            "events {evs:?}"
        );
        assert!(
            !all.contains("</thin>"),
            "mangled closer leaked into reasoning: {evs:?}"
        );
    }

    #[test]
    fn a_quoted_call_example_in_thinking_stays_reasoning_text() {
        let tick = char::from_u32(96).expect("tick").to_string();
        for text in [
            format!("try {tick}{TOOL_OPEN}{tick} like this"),
            format!("{tick}{tick}{tick}xml\n{TOOL_OPEN}\n{tick}{tick}{tick}\nmore"),
        ] {
            for step in [text.len(), 1, 3] {
                let evs = kinds(&run(&text, step));
                assert!(
                    evs.iter().all(|(k, _)| *k == EventKind::Reasoning),
                    "step {step} events {evs:?}"
                );
                let joined: String = evs.iter().map(|(_, t)| t.as_str()).collect();
                assert!(joined.contains(TOOL_OPEN), "step {step} events {evs:?}");
            }
        }
    }

    #[test]
    fn a_closer_before_a_call_in_one_chunk_closes_thinking_first() {
        let full = format!(
            "done{THINK_CLOSE}\n{TOOL_OPEN}{FUNC_OPEN}f>{PARA_OPEN}a>1{PARA_CLOSE}{FUNC_CLOSE}\n{TOOL_CLOSE}"
        );
        let evs = kinds(&run(&full, full.len()));
        assert_eq!(
            evs.iter()
                .filter(|(k, _)| *k == EventKind::ToolCall)
                .count(),
            1,
            "events {evs:?}"
        );
        let reasoning: String = evs
            .iter()
            .filter(|(k, _)| *k == EventKind::Reasoning)
            .map(|(_, t)| t.as_str())
            .collect();
        assert_eq!(reasoning, "done", "events {evs:?}");
    }

    #[test]
    fn history_split_does_not_split_content_quoting_think_close() {
        let req = JsonValue::parse(&format!(
            r#"{{"messages":[{{"role":"assistant","content":"Use `{THINK_CLOSE}` in prose."}},{{"role":"user","content":"next"}}]}}"#
        ))
        .unwrap();
        let (msgs, _, _) = openai_to_messages(&req).unwrap();
        assert!(msgs[0].get("reasoning_content").is_none(), "{msgs:?}");
        assert!(
            msgs[0].get_str("content").unwrap().contains(THINK_CLOSE),
            "{msgs:?}"
        );
    }

    #[test]
    fn token_aware_ignores_spelled_think_close_until_end_thinking() {
        let mut p = OutputParser::new(true, None, false, true, false).with_token_aware(true);
        let spelled = format!("In prose `{THINK_CLOSE}` and {THINK_CLOSE} plain. ");
        let mut evs = Vec::new();
        for b in spelled.as_bytes() {
            evs.extend(p.feed(std::str::from_utf8(&[*b]).unwrap()));
        }
        assert_eq!(p.state, ParserState::Reasoning);
        evs.extend(p.end_thinking());
        assert_eq!(p.state, ParserState::Content);
        evs.extend(p.feed("42"));
        evs.extend(p.finish_with_reason("stop"));
        let merged = kinds(&evs);
        assert_eq!(merged[0].0, EventKind::Reasoning);
        assert!(merged[0].1.contains(THINK_CLOSE));
        assert_eq!(merged.last().unwrap(), &(EventKind::Content, "42".into()));
    }

    #[test]
    fn fallback_quoted_think_end_preserves_backticked_closer() {
        let tick = "`";
        let text = format!("Use {tick}{THINK_CLOSE}{tick} here.{THINK_CLOSE}\n\n42");
        for step in [text.len(), 1, 3] {
            let evs = kinds(&run(&text, step));
            assert_eq!(evs[0].0, EventKind::Reasoning, "step {step}: {evs:?}");
            assert!(evs[0].1.contains(THINK_CLOSE), "step {step}: {evs:?}");
            assert_eq!(
                evs.last().unwrap(),
                &(EventKind::Content, "42".into()),
                "step {step}: {evs:?}"
            );
        }
    }

    #[test]
    fn a_zero_argument_call_survives_the_end_of_sequence() {
        let text = format!("{TOOL_OPEN}{FUNC_OPEN}get_cwd>");
        let evs = run(&text, text.len());
        let found: Vec<&ToolCall> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.as_ref())
            .collect();
        assert_eq!(
            found.len(),
            1,
            "a call with no parameters must still be rescued"
        );
        assert_eq!(found[0].name, "get_cwd");
    }

    #[test]
    fn fallback_render_marks_tool_literals_and_keeps_wrapped_tool_result() {
        let req = JsonValue::parse(
            r#"{
                "messages": [
                    {"role": "user", "content": "Literal </tool_call> and </tool_response> text"},
                    {"role": "tool", "tool_call_id": "c1", "content": "Saw <tool_call> and </tool_response>"},
                    {"role": "user", "content": "<tool_response>inner </tool_call> result</tool_response>"}
                ]
            }"#,
        )
        .unwrap();
        let (msgs, tools, kw) = openai_to_messages(&req).unwrap();
        let rendered = render_chat_prompt(&msgs, tools.as_deref(), &kw);
        let segs = unmark_think_literals(&rendered);
        let plain: Vec<&str> = segs
            .iter()
            .filter_map(|(s, is_plain)| is_plain.then_some(s.as_str()))
            .collect();
        assert_eq!(
            plain,
            vec![
                "</tool_call>",
                "</tool_response>",
                "<tool_call>",
                "</tool_response>",
                "</tool_call>",
            ],
            "segments: {segs:?}"
        );
        let non_plain: String = segs
            .iter()
            .filter_map(|(s, is_plain)| (!is_plain).then_some(s.as_str()))
            .collect();
        assert!(non_plain.contains("<tool_response>\nSaw "));
        assert!(non_plain.contains("<tool_response>inner "));
        assert!(non_plain.contains(" result</tool_response>"));
    }

    #[test]
    fn qwen4_dialect_maps_efforts_and_resolves_conflicts() {
        let make_req = |eff: &str| {
            JsonValue::parse(&format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"reasoning_effort":"{eff}"}}"#
            ))
            .unwrap()
        };
        let (_, _, kw_high) =
            openai_to_messages_with_dialect(&make_req("high"), None, false, TemplateDialect::Qwen4)
                .unwrap();
        assert_eq!(kw_high.reasoning_effort.as_deref(), Some("high"));
        assert!(kw_high.thinking_enabled());

        let (_, _, kw_med) = openai_to_messages_with_dialect(
            &make_req("medium"),
            None,
            false,
            TemplateDialect::Qwen4,
        )
        .unwrap();
        assert_eq!(kw_med.reasoning_effort.as_deref(), Some("high"));

        let (_, _, kw_max) =
            openai_to_messages_with_dialect(&make_req("max"), None, false, TemplateDialect::Qwen4)
                .unwrap();
        assert_eq!(kw_max.reasoning_effort.as_deref(), Some("xhigh"));

        let (_, _, kw_off) =
            openai_to_messages_with_dialect(&make_req("off"), None, false, TemplateDialect::Qwen4)
                .unwrap();
        assert_eq!(kw_off.enable_thinking, Some(false));
        assert_eq!(kw_off.reasoning_effort, None);
        assert!(!kw_off.thinking_enabled());

        let conflict = TemplateKwargs {
            enable_thinking: Some(false),
            reasoning_effort: Some("high".to_string()),
            preserve_thinking: None,
            add_generation_prompt: true,
        }
        .normalized_for_qwen4();
        assert_eq!(conflict.enable_thinking, Some(false));
        assert_eq!(conflict.reasoning_effort, None);

        let anth = JsonValue::parse(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled"},"output_config":{"effort":"high"}}"#,
        )
        .unwrap();
        let (_, _, kw_anth) =
            anthropic_to_messages_with_dialect(&anth, true, None, false, TemplateDialect::Qwen4)
                .unwrap();
        assert_eq!(kw_anth.reasoning_effort.as_deref(), Some("high"));
    }

    #[test]
    fn hybrid_function_json_calls_recover_safely() {
        let tools = JsonValue::parse(
            r#"[{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"},"workdir":{"type":"string"}}}}]"#,
        )
        .unwrap();
        let schemas = tools.as_array().unwrap().to_vec();

        // Exact leaked shape from OpenCode on Qwen4, both wrapped in <tool_call> and bare at EOS.
        let hybrid = r#"<function=shell> < shell({"command": "awk '/MemTotal/ {print $2}' /proc/meminfo\nps -eo pid", "timeout": 30000, "workdir": "/tmp/opencode"})"#;
        for input in [
            format!("<tool_call>\n{hybrid}\n</tool_call>"),
            hybrid.to_string(),
            r#"<tool_call><function=shell>({"command": "ls", "timeout": 5000})</tool_call>"#
                .to_string(),
            "<tool_call>\n<function=shell>\n{\"command\": \"pwd\"}\n</function>\n</tool_call>"
                .to_string(),
            r#"<tool_call><function=shell>{"name": "shell", "arguments": {"command": "id"}}</tool_call>"#
                .to_string(),
        ] {
            let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
                .with_tight_recovery(true);
            let mut evs = p.feed(&input);
            evs.extend(p.finish());
            let calls: Vec<&ToolCall> = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap())
                .collect();
            let content: String = evs
                .iter()
                .filter(|e| e.kind == EventKind::Content)
                .map(|e| e.text.as_str())
                .collect();
            assert_eq!(calls.len(), 1, "expected 1 call for {input:?}");
            assert!(content.is_empty(), "unexpected leaked content {content:?}");
            assert_eq!(calls[0].name, "shell");
            assert!(
                calls[0].arguments.get_str("command").is_some(),
                "missing command arg in {:?}",
                calls[0].arguments
            );
        }

        // Strict rejections: undeclared tool, truncated JSON, trailing prose, mismatched call name.
        for bad in [
            r#"<function=undeclared> < undeclared({"command": "ls"})"#,
            r#"<function=shell> < other({"command": "ls"})"#,
            r#"<function=shell> < shell({"command": "ls""#,
            r#"<function=shell> < shell({"command": "ls"}) extra prose"#,
            "<function=shell>\nnot json at all",
        ] {
            assert!(
                parse_tool_call(bad, Some(&schemas)).is_none(),
                "must reject {bad:?}"
            );
            assert!(
                parse_truncated_tool_call(bad, Some(&schemas)).is_none(),
                "must reject truncated {bad:?}"
            );
        }
    }

    #[test]
    fn openai_and_anthropic_preserve_tool_call_ids() {
        let oai = JsonValue::parse(
            r#"{
                "messages": [
                    {"role": "user", "content": "check both"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_a", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                            {"id": "call_b", "type": "function", "function": {"name": "b", "arguments": "{}"}}
                        ]
                    },
                    {"role": "tool", "tool_call_id": "call_b", "content": "res_b"},
                    {"role": "tool", "tool_call_id": "call_a", "content": "res_a"}
                ]
            }"#,
        )
        .unwrap();
        let (msgs, _, _) = openai_to_messages(&oai).unwrap();
        let tcs = msgs[1].get("tool_calls").unwrap().as_array().unwrap();
        assert_eq!(tcs[0].get_str("id"), Some("call_a"));
        assert_eq!(tcs[1].get_str("id"), Some("call_b"));
        assert_eq!(msgs[2].get_str("tool_call_id"), Some("call_b"));
        assert_eq!(msgs[3].get_str("tool_call_id"), Some("call_a"));

        let anth = JsonValue::parse(
            r#"{
                "messages": [
                    {"role": "user", "content": "check both"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "toolu_1", "name": "a", "input": {}},
                            {"type": "tool_use", "id": "toolu_2", "name": "b", "input": {}}
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "toolu_2", "content": "res_2"},
                            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "res_1"}
                        ]
                    }
                ]
            }"#,
        )
        .unwrap();
        let (amsgs, _, _) = anthropic_to_messages(&anth, true, false).unwrap();
        let atcs = amsgs[1].get("tool_calls").unwrap().as_array().unwrap();
        assert_eq!(atcs[0].get_str("id"), Some("toolu_1"));
        assert_eq!(atcs[1].get_str("id"), Some("toolu_2"));
        assert_eq!(amsgs[2].get_str("tool_call_id"), Some("toolu_2"));
        assert_eq!(amsgs[3].get_str("tool_call_id"), Some("toolu_1"));
    }

    #[test]
    fn dropped_function_prefix_tag_recovers_inside_tool_call() {
        let tools = JsonValue::parse(
            r#"[{"name":"read","parameters":{"type":"object","properties":{"limit":{"type":"integer"},"offset":{"type":"integer"},"path":{"type":"string"}}}}]"#,
        )
        .unwrap();
        let schemas = tools.as_array().unwrap().to_vec();

        // Exact leaked payload from OpenCode on Qwen4: `< read>` instead of `<function=read>`.
        let leaked = "<tool_call>\n< read>\n<parameter=limit>\n60\n</parameter>\n<parameter=offset>\n634\n</parameter>\n<parameter=path>\n/home/jlo/src/talus-turbo-gemma4/rust/crates/talus-model/src/gemma4/weights.rs\n</parameter>\n</function>\n</tool_call>";
        let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs = p.feed(leaked);
        evs.extend(p.finish());
        let calls: Vec<&ToolCall> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .map(|e| e.call.as_ref().unwrap())
            .collect();
        let content: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(calls.len(), 1);
        assert!(content.is_empty(), "unexpected leaked content {content:?}");
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments.get_i64("limit"), Some(60));
        assert_eq!(calls[0].arguments.get_i64("offset"), Some(634));
        assert_eq!(
            calls[0].arguments.get_str("path"),
            Some("/home/jlo/src/talus-turbo-gemma4/rust/crates/talus-model/src/gemma4/weights.rs")
        );

        // Also supports matching </NAME> closer and hybrid JSON args under < NAME>.
        for ok in [
            "<tool_call>\n<read>\n<parameter=path>\nfoo.rs\n</parameter>\n</read>\n</tool_call>",
            "<tool_call>\n< read>{\"path\": \"foo.rs\", \"limit\": 20}\n</tool_call>",
        ] {
            let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
                .with_tight_recovery(true);
            let mut evs = p.feed(ok);
            evs.extend(p.finish());
            let calls: Vec<&ToolCall> = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap())
                .collect();
            assert_eq!(calls.len(), 1, "expected 1 call for {ok:?}");
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arguments.get_str("path"), Some("foo.rs"));
        }

        // Strict rejections: undeclared tool, prose without markers, and bare `< read>` outside <tool_call>.
        assert!(parse_tool_call(
            "< unknown>\n<parameter=x>\n1\n</parameter>\n</function>",
            Some(&schemas)
        )
        .is_none());
        assert!(parse_tool_call("< read>just prose", Some(&schemas)).is_none());
        let bare = "< read>\n<parameter=path>\nfoo.rs\n</parameter>\n</function>";
        let mut p =
            OutputParser::new(false, Some(schemas), true, true, true).with_tight_recovery(true);
        let mut evs = p.feed(bare);
        evs.extend(p.finish());
        assert!(
            evs.iter().all(|e| e.kind != EventKind::ToolCall),
            "bare `< read>` without <tool_call> must remain plain text"
        );
    }

    #[test]
    fn dsml_spaced_and_unclosed_param_recovers_cleanly() {
        let tools = JsonValue::parse(
            r#"[
                {"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}},
                {"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}
            ]"#,
        )
        .unwrap();
        let schemas = tools.as_array().unwrap().to_vec();

        // Exact leaked shape from Qwen4-35B-A3B in OpenCode: spaced `< | | | DSML | | | ...>`
        // and omitted `</ | | | DSML | | | parameter>` before `</ | | | DSML | | | invoke>`.
        let leaked = concat!(
            "Before I conclude, I need to (a) confirm whether that run was even greedy or sampled, and (",
            "< | | | DSML | | | tool_calls> < | | | DSML | | | invoke name=\"shell\"> ",
            "< | | | DSML | | | parameter name=\"command\">",
            "echo \"=== does the server apply request sampling over config? ===\"; ",
            "cd /home/jlo/src/talus-turbo-gemma4/rust && sed -n '1020,1060p' crates/talus-server/src/engine.rs 2>/dev/null; ",
            "echo \"=== g4chat request body (temperature) ===\"; ",
            "grep -n 'temperature|max_tokens|model' /tmp/opencode/g4chat.sh ",
            "</ | | | DSML | | | parameter> ",
            "< | | | DSML | | | parameter name=\"timeout\">30000 ",
            "</ | | | DSML | | | invoke> </ | | | DSML | | | tool_calls>"
        );

        for step in [1, 2, 3, 7, 31, leaked.len()] {
            let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
                .with_tight_recovery(true);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < leaked.len() {
                let mut e = (i + step).min(leaked.len());
                while !leaked.is_char_boundary(e) {
                    e += 1;
                }
                evs.extend(p.feed(&leaked[i..e]));
                i = e;
            }
            evs.extend(p.finish());
            let calls: Vec<&ToolCall> = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap())
                .collect();
            let content: String = evs
                .iter()
                .filter(|e| e.kind == EventKind::Content)
                .map(|e| e.text.as_str())
                .collect();
            assert_eq!(calls.len(), 1, "step {step}: expected 1 call");
            assert_eq!(calls[0].name, "shell");
            assert_eq!(calls[0].arguments.get_i64("timeout"), Some(30000));
            let cmd = calls[0].arguments.get_str("command").unwrap();
            assert!(
                cmd.contains("grep -n 'temperature|max_tokens|model'"),
                "{cmd}"
            );
            assert!(
                !content.contains("DSML") && !content.contains("invoke"),
                "step {step}: leaked DSML into content: {content:?}"
            );
            assert!(content.ends_with("and ("), "step {step}: {content:?}");
        }

        // Standard DeepSeek fullwidth-pipe DSML with multiple invokes in one block.
        let multi = concat!(
            "<｜DSML｜function_calls>\n",
            "<｜DSML｜invoke name=\"read\">\n",
            "<｜DSML｜parameter name=\"path\" string=\"true\">src/lib.rs</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"limit\">50</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "<｜DSML｜invoke name=\"shell\">\n",
            "<｜DSML｜parameter name=\"command\">cargo test</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜function_calls>"
        );
        for step in [1, 3, 13, multi.len()] {
            let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
                .with_tight_recovery(true);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < multi.len() {
                let mut e = (i + step).min(multi.len());
                while !multi.is_char_boundary(e) {
                    e += 1;
                }
                evs.extend(p.feed(&multi[i..e]));
                i = e;
            }
            evs.extend(p.finish());
            let calls: Vec<&ToolCall> = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap())
                .collect();
            assert_eq!(calls.len(), 2, "step {step}: expected 2 calls");
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arguments.get_str("path"), Some("src/lib.rs"));
            assert_eq!(calls[0].arguments.get_i64("limit"), Some(50));
            assert_eq!(calls[1].name, "shell");
            assert_eq!(calls[1].arguments.get_str("command"), Some("cargo test"));
        }

        // Bare DSML invoke, missing outer closer, and truncation at natural EOS vs length stop.
        let bare = "< | | | DSML | | | invoke name=\"shell\">< | | | DSML | | | parameter name=\"command\">pwd</ | | | DSML | | | parameter></ | | | DSML | | | invoke>";
        let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs = p.feed(bare);
        evs.extend(p.finish());
        assert_eq!(
            evs.iter().filter(|e| e.kind == EventKind::ToolCall).count(),
            1
        );

        let no_outer_close = "< | | | DSML | | | tool_calls>\n< | | | DSML | | | invoke name=\"shell\">\n< | | | DSML | | | parameter name=\"command\">ls</ | | | DSML | | | parameter>\n</ | | | DSML | | | invoke>\nDone.";
        let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs = p.feed(no_outer_close);
        evs.extend(p.finish());
        assert_eq!(
            evs.iter().filter(|e| e.kind == EventKind::ToolCall).count(),
            1
        );
        let content: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(content.trim(), "Done.");

        let truncated_eos = "< | | | DSML | | | tool_calls>< | | | DSML | | | invoke name=\"shell\">< | | | DSML | | | parameter name=\"command\">ls";
        let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs = p.feed(truncated_eos);
        evs.extend(p.finish_with_reason("stop"));
        assert_eq!(
            evs.iter().filter(|e| e.kind == EventKind::ToolCall).count(),
            1
        );
        let mut p_len = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs_len = p_len.feed(truncated_eos);
        evs_len.extend(p_len.finish_with_reason("length"));
        assert_eq!(
            evs_len
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .count(),
            0
        );

        // Quoted DSML inside code spans must stay plain text under tight recovery, and
        // non-call `< a < b` text must never stall.
        let quoted = "Example:\n```\n< | | | DSML | | | tool_calls>< | | | DSML | | | invoke name=\"shell\"></ | | | DSML | | | invoke></ | | | DSML | | | tool_calls>\n```\na < b";
        let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs = p.feed(quoted);
        evs.extend(p.finish());
        assert_eq!(
            evs.iter().filter(|e| e.kind == EventKind::ToolCall).count(),
            0
        );
        let content: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(content, quoted);

        // DSML inside unclosed <think> on natural stop rescues into a real tool call.
        let in_think = "<think>let me check\n< | | | DSML | | | tool_calls>< | | | DSML | | | invoke name=\"shell\">< | | | DSML | | | parameter name=\"command\">ls</ | | | DSML | | | parameter></ | | | DSML | | | invoke></ | | | DSML | | | tool_calls>";
        let mut p =
            OutputParser::new(true, Some(schemas), true, true, true).with_tight_recovery(true);
        let mut evs = p.feed(in_think);
        evs.extend(p.finish_with_reason("stop"));
        let calls: Vec<&ToolCall> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .map(|e| e.call.as_ref().unwrap())
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "shell");
        assert_eq!(calls[0].arguments.get_str("command"), Some("ls"));
    }

    #[test]
    fn hybrid_tool_call_invoke_and_bare_invoke_recover_cleanly() {
        let tools = JsonValue::parse(
            r#"[
                {"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}},
                {"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}
            ]"#,
        )
        .unwrap();
        let schemas = tools.as_array().unwrap().to_vec();

        // Exact leaked shape from OpenCode session msg_263880cd3001O5GcOuX786q6q1:
        // `<tool_call><invoke name="shell">\n<parameter name="command">...</parameter>\n</invoke>`
        // with missing `</tool_call>`.
        let leaked = "<tool_call><invoke name=\"shell\">\n<parameter name=\"command\">sed -n '640,720p' /home/jlo/src/talus-turbo-gemma4/rust/crates/talus-model/src/gemma4/engine.rs</parameter>\n</invoke>";
        for step in [1, 2, 3, 7, 31, leaked.len()] {
            let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
                .with_tight_recovery(true);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < leaked.len() {
                let mut e = (i + step).min(leaked.len());
                while !leaked.is_char_boundary(e) {
                    e += 1;
                }
                evs.extend(p.feed(&leaked[i..e]));
                i = e;
            }
            evs.extend(p.finish());
            let calls: Vec<&ToolCall> = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap())
                .collect();
            let content: String = evs
                .iter()
                .filter(|e| e.kind == EventKind::Content)
                .map(|e| e.text.as_str())
                .collect();
            assert_eq!(calls.len(), 1, "step {step}: expected 1 call");
            assert_eq!(calls[0].name, "shell");
            assert_eq!(
                calls[0].arguments.get_str("command"),
                Some("sed -n '640,720p' /home/jlo/src/talus-turbo-gemma4/rust/crates/talus-model/src/gemma4/engine.rs")
            );
            assert!(
                content.is_empty(),
                "step {step}: leaked content {content:?}"
            );
        }

        // Wrapped with `</tool_call>`, unclosed parameter before `</invoke>`, and multiple invokes.
        let wrapped_multi = concat!(
            "<tool_call>\n",
            "<invoke name=\"read\">\n",
            "<parameter name=\"path\">src/lib.rs</parameter>\n",
            "<parameter name=\"limit\">50\n",
            "</invoke>\n",
            "<invoke name=\"shell\">\n",
            "<parameter=command>cargo test</parameter>\n",
            "</invoke>\n",
            "</tool_call>"
        );
        for step in [1, 5, 17, wrapped_multi.len()] {
            let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
                .with_tight_recovery(true);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < wrapped_multi.len() {
                let mut e = (i + step).min(wrapped_multi.len());
                while !wrapped_multi.is_char_boundary(e) {
                    e += 1;
                }
                evs.extend(p.feed(&wrapped_multi[i..e]));
                i = e;
            }
            evs.extend(p.finish());
            let calls: Vec<&ToolCall> = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap())
                .collect();
            assert_eq!(calls.len(), 2, "step {step}: expected 2 calls");
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arguments.get_str("path"), Some("src/lib.rs"));
            assert_eq!(calls[0].arguments.get_i64("limit"), Some(50));
            assert_eq!(calls[1].name, "shell");
            assert_eq!(calls[1].arguments.get_str("command"), Some("cargo test"));
        }

        // Missing `</tool_call>` followed by newline and trailing prose still closes cleanly.
        let midstream_no_tc_close = "<tool_call><invoke name=\"shell\"><parameter name=\"command\">ls</parameter></invoke>\nDone.";
        let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs = p.feed(midstream_no_tc_close);
        evs.extend(p.finish());
        assert_eq!(
            evs.iter().filter(|e| e.kind == EventKind::ToolCall).count(),
            1
        );
        let content: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(content.trim(), "Done.");

        // Bare `<invoke name="...">` at line start outside code (without `<tool_call>`),
        // split right across `"<invoke"` boundary.
        let bare_pieces = [
            "Checking now.\n<invoke",
            " name=\"shell\">\n<parameter name=\"command\">pwd</parameter>\n</invoke>\nAfter.",
        ];
        let mut p = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs = Vec::new();
        for piece in bare_pieces {
            evs.extend(p.feed(piece));
        }
        evs.extend(p.finish());
        let calls: Vec<&ToolCall> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .map(|e| e.call.as_ref().unwrap())
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "shell");
        assert_eq!(calls[0].arguments.get_str("command"), Some("pwd"));
        let content: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert!(
            content.contains("Checking now.") && content.contains("After."),
            "{content:?}"
        );

        // Truncated `<tool_call><invoke ...>` at natural EOS rescues; budget stop does not.
        let truncated = "<tool_call><invoke name=\"shell\"><parameter name=\"command\">ls";
        let mut p_stop = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs_stop = p_stop.feed(truncated);
        evs_stop.extend(p_stop.finish_with_reason("stop"));
        assert_eq!(
            evs_stop
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .count(),
            1
        );
        let mut p_len = OutputParser::new(false, Some(schemas.clone()), true, true, true)
            .with_tight_recovery(true);
        let mut evs_len = p_len.feed(truncated);
        evs_len.extend(p_len.finish_with_reason("length"));
        assert_eq!(
            evs_len
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .count(),
            0
        );

        // Quoted code fences, undeclared tools, and `<invoked>` prose stay plain text.
        let ignored = "I invoked <invoked> nothing.\n```\n<tool_call><invoke name=\"shell\"><parameter name=\"command\">ls</parameter></invoke></tool_call>\n```\n<invoke name=\"undeclared\"><parameter name=\"x\">1</parameter></invoke>";
        let mut p =
            OutputParser::new(false, Some(schemas), true, true, true).with_tight_recovery(true);
        let mut evs = p.feed(ignored);
        evs.extend(p.finish());
        assert_eq!(
            evs.iter().filter(|e| e.kind == EventKind::ToolCall).count(),
            0
        );
        let content: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(content, ignored);
    }

    #[test]
    fn mistral_tool_calls_stream_and_parallel_parse() {
        let tools = JsonValue::parse(
            r#"[
                {"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}},
                {"name":"grep","parameters":{"type":"object","properties":{"pattern":{"type":"string"}}}}
            ]"#,
        )
        .unwrap();
        let schemas = tools.as_array().unwrap().to_vec();

        // Thinking followed by two back-to-back NemoChonk/Mistral tool calls, including nested
        // braces/strings inside JSON arguments, tested across full-chunk and 1-byte streaming.
        let sample = r#"[THINK]Inspecting files.[/THINK][TOOL_CALLS]read[ARGS]{"path":"src/main.rs","note":"{brace}"}[TOOL_CALLS]grep[ARGS]{"pattern":"[TOOL_CALLS]"}"#;
        for step in [sample.len(), 7, 1] {
            let mut p = OutputParser::new(true, Some(schemas.clone()), true, true, true)
                .with_think_dialect("[THINK]".into(), "[/THINK]".into(), true)
                .with_tight_recovery(true);
            let mut evs = Vec::new();
            let mut i = 0;
            while i < sample.len() {
                let mut e = (i + step).min(sample.len());
                while !sample.is_char_boundary(e) {
                    e += 1;
                }
                evs.extend(p.feed(&sample[i..e]));
                i = e;
            }
            evs.extend(p.finish());
            let reasoning: String = evs
                .iter()
                .filter(|e| e.kind == EventKind::Reasoning)
                .map(|e| e.text.as_str())
                .collect();
            let content: String = evs
                .iter()
                .filter(|e| e.kind == EventKind::Content)
                .map(|e| e.text.as_str())
                .collect();
            let calls: Vec<&ToolCall> = evs
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| e.call.as_ref().unwrap())
                .collect();
            assert_eq!(reasoning, "Inspecting files.", "step={step}");
            assert!(content.is_empty(), "step={step} content={content:?}");
            assert_eq!(calls.len(), 2, "step={step} calls={calls:?}");
            assert_eq!(calls[0].name, "read");
            assert_eq!(calls[0].arguments.get_str("path"), Some("src/main.rs"));
            assert_eq!(calls[0].arguments.get_str("note"), Some("{brace}"));
            assert_eq!(calls[1].name, "grep");
            assert_eq!(calls[1].arguments.get_str("pattern"), Some("[TOOL_CALLS]"));
        }

        // Direct [TOOL_CALLS] without a preceding [THINK] block when thinking_tagged=true.
        let direct = r#"[TOOL_CALLS]read[ARGS]{"path":"Cargo.toml"}"#;
        let mut p = OutputParser::new(true, Some(schemas.clone()), true, true, true)
            .with_think_dialect("[THINK]".into(), "[/THINK]".into(), true)
            .with_tight_recovery(true);
        let mut evs = p.feed(direct);
        evs.extend(p.finish());
        let calls: Vec<&ToolCall> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .map(|e| e.call.as_ref().unwrap())
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments.get_str("path"), Some("Cargo.toml"));

        // Forced tool_choice in nemochonk dialect emits [TOOL_CALLS] prefix.
        let req_choice = JsonValue::from("required");
        assert_eq!(
            forced_call_with_dialect(Some(&req_choice), Some(&schemas), true).unwrap(),
            Some("[TOOL_CALLS]".to_string())
        );
        let fn_choice =
            JsonValue::parse(r#"{"type":"function","function":{"name":"read"}}"#).unwrap();
        assert_eq!(
            forced_call_with_dialect(Some(&fn_choice), Some(&schemas), true).unwrap(),
            Some("[TOOL_CALLS]read[ARGS]".to_string())
        );
    }

    #[test]
    fn mistral_tool_call_repairs_malformed_keys() {
        let tools = JsonValue::parse(r#"[{"name":"read"}]"#).unwrap();
        let schemas = tools.as_array().unwrap().to_vec();

        // Exact failure from long-context NemoChonk run: parenthesized key `(limit): 280`.
        let paren_key = r#"[TOOL_CALLS]read[ARGS]{"path": "/home/jlo/src/talus-turbo-unify/rust/crates/talus-model/src/qwen4exp/runtime.rs", "offset": 1, (limit): 280}"#;
        let mut p = OutputParser::new(true, Some(schemas.clone()), true, true, true)
            .with_think_dialect("[THINK]".into(), "[/THINK]".into(), true)
            .with_tight_recovery(true);
        let mut evs = p.feed(paren_key);
        evs.extend(p.finish());
        let calls: Vec<&ToolCall> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .map(|e| e.call.as_ref().unwrap())
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert_eq!(
            calls[0].arguments.get_str("path"),
            Some("/home/jlo/src/talus-turbo-unify/rust/crates/talus-model/src/qwen4exp/runtime.rs")
        );
        assert_eq!(
            calls[0].arguments.get("offset").and_then(|v| v.as_f64()),
            Some(1.0)
        );
        assert_eq!(
            calls[0].arguments.get("limit").and_then(|v| v.as_f64()),
            Some(280.0)
        );

        // Bare unquoted key, nested object, array, and literal `(limit):` inside a string value.
        let nested = r#"[TOOL_CALLS]read[ARGS]{"path": "(limit): kept", "items": [1, 2], opts: {(limit): 5}}"#;
        let mut p = OutputParser::new(true, Some(schemas.clone()), true, true, true)
            .with_think_dialect("[THINK]".into(), "[/THINK]".into(), true)
            .with_tight_recovery(true);
        let mut evs = p.feed(nested);
        evs.extend(p.finish());
        let calls: Vec<&ToolCall> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .map(|e| e.call.as_ref().unwrap())
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get_str("path"), Some("(limit): kept"));
        assert_eq!(
            calls[0]
                .arguments
                .get("opts")
                .and_then(|v| v.get("limit"))
                .and_then(|v| v.as_f64()),
            Some(5.0)
        );

        // Unrepairable JSON still falls back to raw content rather than panicking.
        let broken = r#"[TOOL_CALLS]read[ARGS]{"path": }"#;
        let mut p = OutputParser::new(true, Some(schemas), true, true, true)
            .with_think_dialect("[THINK]".into(), "[/THINK]".into(), true)
            .with_tight_recovery(true);
        let mut evs = p.feed(broken);
        evs.extend(p.finish());
        let content: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(content, broken);
    }
}

#[cfg(test)]
mod think_dialect_tests {
    use super::*;

    /// Drives `text` through a parser armed with a gemma4-style channel
    /// dialect (arm-on-encounter), returning (kind, text) pairs with
    /// neighbouring kinds joined.
    fn run_tagged(text: &str) -> Vec<(EventKind, String)> {
        let mut p = OutputParser::new(true, None, true, false, true).with_think_dialect(
            "<|channel>thought\n".to_string(),
            "<channel|>".to_string(),
            true,
        );
        let mut evs = p.feed(text);
        evs.extend(p.finish());
        let mut out: Vec<(EventKind, String)> = Vec::new();
        for ev in evs {
            match out.last_mut() {
                Some(last) if last.0 == ev.kind => last.1.push_str(&ev.text),
                _ => out.push((ev.kind, ev.text)),
            }
        }
        out
    }

    #[test]
    fn a_channel_arms_reasoning_and_the_closer_returns_to_content() {
        let evs =
            run_tagged("<|channel>thought\nthree plus four is seven<channel|>The answer is 7.");
        assert_eq!(
            evs,
            vec![
                (EventKind::Reasoning, "three plus four is seven".to_string()),
                (EventKind::Content, "The answer is 7.".to_string()),
            ]
        );
    }

    #[test]
    fn a_marker_free_stream_never_arms_and_stays_content() {
        // The whole point of arm-on-encounter: a thinking-off generation is
        // clean `content` end to end even though the parser was armed.
        assert_eq!(
            run_tagged("Paris."),
            vec![(EventKind::Content, "Paris.".to_string())]
        );
    }

    #[test]
    fn content_before_the_opener_is_emitted_then_the_channel_arms() {
        let evs = run_tagged("Short. <|channel>thought\nwhy it adds up<channel|>Done.");
        assert_eq!(
            evs,
            vec![
                (EventKind::Content, "Short. ".to_string()),
                (EventKind::Reasoning, "why it adds up".to_string()),
                (EventKind::Content, "Done.".to_string()),
            ]
        );
    }

    #[test]
    fn dialect_markers_split_across_feeds_still_arm() {
        // Feed boundaries may fall anywhere inside a marker; the hold-back
        // must keep the partial suffix out of `content`.
        let mut p = OutputParser::new(true, None, true, false, true).with_think_dialect(
            "<|channel>thought\n".to_string(),
            "<channel|>".to_string(),
            true,
        );
        let mut got: Vec<(EventKind, String)> = Vec::new();
        for piece in [
            "Par",
            "is.",
            "<|chan",
            "nel>thoug",
            "ht\nbecause<cha",
            "nnel|>",
            "Seven.",
        ] {
            for ev in p.feed(piece) {
                match got.last_mut() {
                    Some(last) if last.0 == ev.kind => last.1.push_str(&ev.text),
                    _ => got.push((ev.kind, ev.text)),
                }
            }
        }
        got.extend(p.finish().into_iter().map(|ev| (ev.kind, ev.text)));
        assert_eq!(
            got,
            vec![
                (EventKind::Content, "Paris.".to_string()),
                (EventKind::Reasoning, "because".to_string()),
                (EventKind::Content, "Seven.".to_string()),
            ]
        );
    }
}
