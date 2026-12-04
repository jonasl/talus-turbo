//! #1178/#1840 think-repair: a thought that ends on a closer written as
//! literal text is reopened and fed back, not reported dead. The mock
//! engine speaks the native specials, so the repairs drive the loopback
//! as a model would.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

use talus_server::config::ServerConfig;
use talus_server::engine::ScriptedMockEngine;
use talus_server::json::JsonValue;
use talus_server::server::{ServerHandle, ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

fn http_req(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        ),
    };
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let code = resp.split_whitespace().nth(1).unwrap().parse().unwrap();
    let (_head, payload) = resp.split_once("\r\n\r\n").unwrap();
    (code, payload.to_string())
}

fn http(port: u16, body: &str) -> (u16, JsonValue) {
    let (code, payload) = http_req(port, "POST", "/v1/chat/completions", Some(body));
    (code, JsonValue::parse(&payload).unwrap_or(JsonValue::Null))
}

fn start_with_engine(
    repair: bool,
    scripts: Vec<String>,
) -> (ServerHandle, Arc<ScriptedMockEngine>) {
    let tok = ByteTokenizer::new();
    let engine = Arc::new(ScriptedMockEngine::with_scripts(scripts));
    let mut cfg = ServerConfig {
        model_name: "think-repair".to_string(),
        port: 0,
        ..Default::default()
    };
    cfg.think_repair = repair;
    let state = Arc::new(ServiceState::new(cfg, engine.clone(), tok));
    (TalusServer::bind(state).unwrap().start_background(), engine)
}

fn start(repair: bool, scripts: Vec<String>) -> ServerHandle {
    start_with_engine(repair, scripts).0
}

const THINKING: &str = r#"{"model": "think-repair", "messages": [{"role": "user", "content": "answer me"}], "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": true}}"#;

fn message(body: &JsonValue, field: &str) -> String {
    body.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|ch| ch.get("message"))
        .and_then(|m| m.get(field))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string()
}

fn death_scripts() -> Vec<String> {
    // First pass: the thought dies on a native ender with no closer.
    // Second pass: the continuation the remedy bought, answering clean.
    vec![
        "Thinking it over.<|im_end|>".to_string(),
        "The answer is forty-two.".to_string(),
    ]
}

fn code_writeback_scripts() -> Vec<String> {
    // First pass: EOS fires inside an open inline backtick while the model
    // reaches for `<|im_end|>`. Second pass: closes the backtick and `</think>`.
    vec![
        "Marker: `<|im_end|>".to_string(),
        format!("` is the ender.{}</think>\n\nThe answer is forty-two.", ""),
    ]
}

fn fence_scripts() -> Vec<String> {
    // First pass: `</think>` special token (`ID_THINK_CLOSE`) lands inside an
    // open markdown fence (fence at line start). Second pass: closes the fence,
    // emits real `</think>`, and answers cleanly.
    vec![
        "Computing:\n```\n</think>".to_string(),
        "\n```\n</think>\n\nThe answer is forty-two.".to_string(),
    ]
}

/// #1178/#1886: EOS inside an open code span in reasoning writes the stop
/// token's text back as plain bytes in both `reasoning_content` and the
/// rebuilt prompt, keeping thinking open so the model finishes cleanly.
#[test]
fn writeback_finishes_a_thought_the_model_cut_short() {
    let (srv, engine) = start_with_engine(true, code_writeback_scripts());
    let (code, body) = http(srv.port(), THINKING);
    assert_eq!(code, 200, "{body:?}");
    let content = message(&body, "content");
    let reasoning = message(&body, "reasoning_content");
    assert_eq!(content, "The answer is forty-two.", "{body:?}");
    assert!(
        reasoning.contains("<|im_end|>"),
        "the written-back ender missed reasoning: {reasoning:?}"
    );
    assert_eq!(
        body.get_usize("thinking_continuations"),
        None,
        "a repair wore the continuation's clothes: {body:?}"
    );
    assert_eq!(
        body.get_bool("ended_inside_thinking"),
        None,
        "the repaired turn still reported its death: {body:?}"
    );
    let tok = ByteTokenizer::new();
    let prompt2 = engine.last_prompt();
    let decoded = tok.decode(&prompt2);
    assert!(
        decoded.ends_with("Marker: `<|im_end|>"),
        "Pass 2 prompt lost Pass 1 prefix or write-back: {decoded:?}"
    );
    let im_end_id = tok.encode("<|im_end|>", true)[0];
    let plain_tail = tok.encode_plain("<|im_end|>");
    assert!(
        prompt2.ends_with(&plain_tail) && !plain_tail.contains(&im_end_id),
        "write-back tail was not encoded as plain bytes: {prompt2:?}"
    );
}

/// The death's tool-call twin: the turn dies unclosed, and what emerges
/// on top of the forced continuation is a call, not prose. Pass 2's prompt
/// keeps Pass 1's tokens plus `REASONING_CLOSE` without injecting EOS.
fn call_death_scripts() -> Vec<String> {
    let mut call = String::new();
    call = call + "<tool_cal" + "l>\n";
    call = call + "<function=" + "shell>\n";
    call = call + "<parameter=command" + ">\nls /tmp\n";
    call = call + "</parameter" + ">\n";
    call = call + "</function" + ">\n";
    call = call + "</tool_cal" + "l>";
    vec!["I should list the directory.<|im_end|>".to_string(), call]
}

/// The OpenCode failure mode end to end: the turn dies unclosed, the
/// continuation closes it, and what emerges is a structured call:
/// `finish_reason: "tool_calls"`, parsed arguments, no call markup in `content`,
/// and Pass 1 tokens preserved in Pass 2's prompt without EOS injection.
#[test]
fn a_repaired_turn_still_hands_over_its_tool_call() {
    let (srv, engine) = start_with_engine(true, call_death_scripts());
    let (_, body) = http(
        srv.port(),
        r#"{"model": "think-repair", "messages": [{"role": "user", "content": "list it"}], "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": true}, "tools": [{"type": "function", "function": {"name": "shell", "description": "Run a command.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]}"#,
    );
    let choice = body
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .unwrap_or(&JsonValue::Null);
    assert_eq!(
        choice.get_str("finish_reason"),
        Some("tool_calls"),
        "the repaired turn never reached its call: {body:?}"
    );
    let call = choice
        .get("message")
        .and_then(|m| m.get("tool_calls"))
        .and_then(|t| t.as_array())
        .and_then(|a| a.first());
    let name = call
        .and_then(|c| c.get("function"))
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str());
    let args = call
        .and_then(|c| c.get("function"))
        .and_then(|f| f.get("arguments"))
        .and_then(|n| n.as_str());
    assert_eq!(name, Some("shell"), "the call arrived unnamed: {body:?}");
    let parsed = JsonValue::parse(args.unwrap_or("null")).unwrap_or(JsonValue::Null);
    assert_eq!(
        parsed.get_str("command"),
        Some("ls /tmp"),
        "the call's arguments were mangled past the repair: {body:?}"
    );
    assert!(
        !message(&body, "content").contains("<tool_call>"),
        "call markup rode out on the content channel: {body:?}"
    );
    let tok = ByteTokenizer::new();
    let prompt2 = engine.last_prompt();
    let decoded = tok.decode(&prompt2);
    assert!(
        decoded.ends_with("I should list the directory.\n</think>\n\n"),
        "Pass 2 prompt missed Pass 1 thought or REASONING_CLOSE: {decoded:?}"
    );
    let im_end_id = tok.encode("<|im_end|>", true)[0];
    assert!(
        !prompt2[prompt2.len().saturating_sub(40)..].contains(&im_end_id),
        "Pass 2 prompt injected <|im_end|> before </think>: {prompt2:?}"
    );
}

/// Without `think_repair`, a plain unclosed-thought death uses the forced
/// continuation (`thinking_continuations: 1`) and still answers.
#[test]
fn without_the_flag_the_legacy_continuation_runs() {
    let srv = start(false, death_scripts());
    let (code, body) = http(srv.port(), THINKING);
    assert_eq!(code, 200, "{body:?}");
    let content = message(&body, "content");
    assert!(
        content.contains("forty-two"),
        "the legacy continuation stopped answering: {body:?}"
    );
    assert_eq!(
        body.get_usize("thinking_continuations"),
        Some(1),
        "the forced continuation did not run: {body:?}"
    );
}

/// #1886: a `</think>` special token inside a markdown code fence is swapped
/// for plain bytes when `think_repair` is on, keeping thinking open and
/// preserving the prefix + plain `</think>` in Pass 2's prompt.
#[test]
fn a_mid_thinking_closer_dies_seen_by_both_remedies() {
    let srv = start(false, fence_scripts());
    let (code, body) = http(srv.port(), THINKING);
    assert_eq!(code, 200, "{body:?}");
    // With think_repair off, pass 1 ends on the first `</think>` (`Content`) and
    // treats the remaining text as content (`The answer is forty-two.` in pass 1).
    assert!(
        message(&body, "content").contains("</think>") || message(&body, "content").is_empty(),
        "without think_repair, fenced closer was not treated literally: {body:?}"
    );

    let (srv, engine) = start_with_engine(true, fence_scripts());
    let (_, body) = http(srv.port(), THINKING);
    assert_eq!(
        message(&body, "content"),
        "The answer is forty-two.",
        "the guard left the fenced closer in content: {body:?}"
    );
    assert!(
        message(&body, "reasoning_content").contains("Computing:\n```\n</think>\n```"),
        "fenced closer missing from reasoning: {body:?}"
    );
    assert_eq!(
        body.get_usize("thinking_continuations"),
        None,
        "the guard's rescue wore the continuation's clothes: {body:?}"
    );
    let tok = ByteTokenizer::new();
    let prompt2 = engine.last_prompt();
    let think_close_id = tok.think_end_id().unwrap();
    let plain_close = tok.encode_plain("</think>");
    assert!(
        prompt2.ends_with(&plain_close) && !prompt2[prompt2.len() - 16..].contains(&think_close_id),
        "Pass 2 prompt still carried special ID_THINK_CLOSE: {prompt2:?}"
    );
}

/// Client stop strings in answer content stay honored even with `think_repair`.
#[test]
fn client_stop_word_is_not_overridden_by_think_repair() {
    let srv = start(
        true,
        vec!["Thinking.</think>\n\nHello STOP_HERE world".to_string()],
    );
    let req = r#"{"model": "think-repair", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200, "stop": ["STOP_HERE"], "chat_template_kwargs": {"enable_thinking": true}}"#;
    let (code, body) = http(srv.port(), req);
    assert_eq!(code, 200, "{body:?}");
    assert_eq!(message(&body, "content"), "Hello ", "{body:?}");
    assert_eq!(body.get_usize("thinking_continuations"), None, "{body:?}");
}

/// #1814 / #1886 telemetry lands in `/metrics`, `/metrics?format=prometheus`,
/// and `/metrics/prometheus`.
#[test]
fn metrics_record_ended_inside_thinking_swaps_writes_and_continuations() {
    let srv = start(
        true,
        vec![
            "Computing:\n```\n</think>".to_string(),
            "\n```\nMarker: `<|im_end|>".to_string(),
            "` done.</think>\n\n42".to_string(),
            "Thinking it over.<|im_end|>".to_string(),
            "<|im_end|>".to_string(),
            "<|im_end|>".to_string(),
        ],
    );
    let (code, _) = http(srv.port(), THINKING);
    assert_eq!(code, 200);
    let (code, capped) = http(srv.port(), THINKING);
    assert_eq!(code, 200);
    assert_eq!(capped.get_bool("ended_inside_thinking"), Some(true));
    assert_eq!(capped.get_usize("thinking_continuations"), Some(2));

    let (mcode, mraw) = http_req(srv.port(), "GET", "/metrics", None);
    assert_eq!(mcode, 200);
    let metrics = JsonValue::parse(&mraw).unwrap();
    let totals = metrics.get("totals").unwrap();
    assert_eq!(totals.get_u64("ended_inside_thinking"), Some(4));
    assert_eq!(totals.get_u64("think_repair_swaps"), Some(1));
    assert_eq!(totals.get_u64("think_repair_writes"), Some(1));
    assert_eq!(totals.get_u64("thinking_continuations"), Some(2));

    for path in ["/metrics?format=prometheus", "/metrics/prometheus"] {
        let (pcode, praw) = http_req(srv.port(), "GET", path, None);
        assert_eq!(pcode, 200, "{path}");
        assert!(
            praw.contains("strata:totals_ended_inside_thinking_total")
                && praw.contains("strata:totals_think_repair_swaps_total")
                && praw.contains("strata:totals_think_repair_writes_total")
                && praw.contains("strata:totals_thinking_continuations_total"),
            "{path}: {praw}"
        );
    }
}

/// `/v1/responses` and `/v1/messages` (sync and streaming) expose
/// `ended_inside_thinking` and `thinking_continuations` just like chat completions.
#[test]
fn responses_and_messages_expose_thinking_metadata() {
    // 1. /v1/responses non-streaming and streaming (forced continuation -> answer)
    let srv = start(true, death_scripts());
    let r_req = r#"{"model": "think-repair", "input": "answer me", "max_output_tokens": 200}"#;
    let (code, r_raw) = http_req(srv.port(), "POST", "/v1/responses", Some(r_req));
    assert_eq!(code, 200, "{r_raw}");
    let r_json = JsonValue::parse(&r_raw).unwrap();
    assert_eq!(
        r_json.get_usize("thinking_continuations"),
        Some(1),
        "{r_raw}"
    );
    assert_eq!(r_json.get_bool("ended_inside_thinking"), None, "{r_raw}");

    let srv_s = start(
        true,
        vec!["Stuck.<|im_end|>".to_string(), "<|im_end|>".to_string()],
    );
    let r_stream = r#"{"model": "think-repair", "input": "answer me", "max_output_tokens": 200, "stream": true}"#;
    let (code, s_raw) = http_req(srv_s.port(), "POST", "/v1/responses", Some(r_stream));
    assert_eq!(code, 200, "{s_raw}");
    assert!(
        s_raw.contains(r#""ended_inside_thinking": true"#)
            && s_raw.contains(r#""thinking_continuations": 2"#),
        "{s_raw}"
    );

    // 2. /v1/messages non-streaming and streaming
    let srv_m = start(true, death_scripts());
    let m_req = r#"{"model": "think-repair", "messages": [{"role": "user", "content": "answer me"}], "max_tokens": 200, "thinking": {"type": "enabled"}}"#;
    let (code, m_raw) = http_req(srv_m.port(), "POST", "/v1/messages", Some(m_req));
    assert_eq!(code, 200, "{m_raw}");
    let m_json = JsonValue::parse(&m_raw).unwrap();
    assert_eq!(
        m_json.get_usize("thinking_continuations"),
        Some(1),
        "{m_raw}"
    );
    assert_eq!(m_json.get_bool("ended_inside_thinking"), None, "{m_raw}");

    let srv_ms = start(
        true,
        vec!["Stuck.<|im_end|>".to_string(), "<|im_end|>".to_string()],
    );
    let m_stream = r#"{"model": "think-repair", "messages": [{"role": "user", "content": "answer me"}], "max_tokens": 200, "thinking": {"type": "enabled"}, "stream": true}"#;
    let (code, ms_raw) = http_req(srv_ms.port(), "POST", "/v1/messages", Some(m_stream));
    assert_eq!(code, 200, "{ms_raw}");
    assert!(
        ms_raw.contains(r#""ended_inside_thinking": true"#)
            && ms_raw.contains(r#""thinking_continuations": 2"#),
        "{ms_raw}"
    );
}

/// An unclosed inline backtick on an earlier line must not trap `\n</think>`,
/// and an unclosed fence swaps `</think>` at most once before allowing exit.
#[test]
fn earlier_backtick_and_forgotten_fence_do_not_trap_think_close() {
    // 1. Unclosed inline backtick on previous line + `\n</think>\n\n42` -> 0 swaps.
    let srv = start(
        true,
        vec!["Check `#if MMVQ\n</think>\n\nThe answer is 42.".to_string()],
    );
    let (code, body) = http(srv.port(), THINKING);
    assert_eq!(code, 200, "{body:?}");
    assert_eq!(message(&body, "content"), "The answer is 42.", "{body:?}");
    assert_eq!(body.get_usize("thinking_continuations"), None, "{body:?}");
    let (_, mraw) = http_req(srv.port(), "GET", "/metrics", None);
    let totals = JsonValue::parse(&mraw)
        .unwrap()
        .get("totals")
        .unwrap()
        .clone();
    assert_eq!(totals.get_u64("think_repair_swaps"), Some(0), "{mraw}");

    // 2. Forgotten closing fence: 1st `</think>` swaps once, 2nd closes thinking.
    let srv_f = start(
        true,
        vec![
            "```c\n#if X\n</think>".to_string(),
            "\n</think>\n\nThe answer is 42.".to_string(),
        ],
    );
    let (code, body_f) = http(srv_f.port(), THINKING);
    assert_eq!(code, 200, "{body_f:?}");
    assert_eq!(
        message(&body_f, "content"),
        "The answer is 42.",
        "{body_f:?}"
    );
    assert_eq!(
        body_f.get_usize("thinking_continuations"),
        None,
        "{body_f:?}"
    );
    let (_, mraw_f) = http_req(srv_f.port(), "GET", "/metrics", None);
    let totals_f = JsonValue::parse(&mraw_f)
        .unwrap()
        .get("totals")
        .unwrap()
        .clone();
    assert_eq!(totals_f.get_u64("think_repair_swaps"), Some(1), "{mraw_f}");
}

/// If `WriteBack` fires once and the model still emits `<|im_end|>`, it must
/// never emit `<|im_end|><|im_end|>` or lock out `Carry::Forced`, and EOS
/// right after a closing XML tag skips `WriteBack` straight to `Carry::Forced`.
#[test]
fn writeback_never_repeats_or_starves_forced_continuation() {
    // 1. Same-line inline backtick triggers 1 write-back, then immediately falls
    // back to Forced when Pass 2 also ends on `<|im_end|>`.
    let srv = start(
        true,
        vec![
            "Marker: `<|im_end|>".to_string(),
            "<|im_end|>".to_string(),
            "The answer is 42.".to_string(),
        ],
    );
    let (code, body) = http(srv.port(), THINKING);
    assert_eq!(code, 200, "{body:?}");
    assert_eq!(message(&body, "content"), "The answer is 42.", "{body:?}");
    assert_eq!(
        body.get_usize("thinking_continuations"),
        Some(1),
        "{body:?}"
    );
    let reasoning = message(&body, "reasoning_content");
    assert_eq!(
        reasoning.matches("<|im_end|>").count(),
        1,
        "write-back duplicated <|im_end|>: {reasoning:?}"
    );

    // 2. Unclosed fence + `</invoke><|im_end|>` skips WriteBack and uses Forced.
    let srv2 = start(
        true,
        vec![
            "```c\n#if X\n</invoke><|im_end|>".to_string(),
            "The answer is 42.".to_string(),
        ],
    );
    let (code, body2) = http(srv2.port(), THINKING);
    assert_eq!(code, 200, "{body2:?}");
    assert_eq!(message(&body2, "content"), "The answer is 42.", "{body2:?}");
    assert_eq!(
        body2.get_usize("thinking_continuations"),
        Some(1),
        "{body2:?}"
    );
    assert!(
        !message(&body2, "reasoning_content").contains("<|im_end|>"),
        "write-back fired after </invoke>: {body2:?}"
    );
}

/// A declared `<tool_call>` stranded at the tail of reasoning by a forgotten
/// fence is rescued on natural EOS without extra passes, while an earlier fenced
/// example followed by more prose is left untouched.
#[test]
fn tail_tool_call_stranded_by_forgotten_fence_is_rescued() {
    let mut fenced_call = String::from("```c\n#define X 1\n\n");
    fenced_call = fenced_call + "<tool_cal" + "l>\n";
    fenced_call = fenced_call + "<function=" + "shell>\n";
    fenced_call = fenced_call + "<parameter=command" + ">\necho ok\n";
    fenced_call = fenced_call + "</parameter" + ">\n";
    fenced_call = fenced_call + "</function" + ">\n";
    fenced_call = fenced_call + "</tool_cal" + "l><|im_end|>";
    let srv = start(true, vec![fenced_call]);
    let (code, body) = http(
        srv.port(),
        r#"{"model": "think-repair", "messages": [{"role": "user", "content": "run"}], "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": true}, "tools": [{"type": "function", "function": {"name": "shell", "description": "Run", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]}"#,
    );
    assert_eq!(code, 200, "{body:?}");
    let choice = &body.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(
        choice.get_str("finish_reason"),
        Some("tool_calls"),
        "{body:?}"
    );
    let call = &choice
        .get("message")
        .unwrap()
        .get("tool_calls")
        .unwrap()
        .as_array()
        .unwrap()[0];
    assert_eq!(
        call.get("function").unwrap().get_str("name"),
        Some("shell"),
        "{body:?}"
    );
    assert_eq!(body.get_usize("thinking_continuations"), None, "{body:?}");
    assert_eq!(body.get_bool("ended_inside_thinking"), None, "{body:?}");

    // Fenced example followed by closing fence + answer must NOT trigger rescue.
    let mut fenced_doc = String::from("```xml\n");
    fenced_doc =
        fenced_doc + "<tool_cal" + "l>\n<function=shell></function></tool_cal" + "l>\n```\n";
    fenced_doc = fenced_doc + "Not a call.</think>\n\nPlain answer.";
    let srv_doc = start(true, vec![fenced_doc]);
    let (_, body_doc) = http(
        srv_doc.port(),
        r#"{"model": "think-repair", "messages": [{"role": "user", "content": "explain"}], "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": true}, "tools": [{"type": "function", "function": {"name": "shell", "description": "Run", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]}"#,
    );
    assert_eq!(
        body_doc.get("choices").unwrap().as_array().unwrap()[0].get_str("finish_reason"),
        Some("stop"),
        "{body_doc:?}"
    );
    assert_eq!(
        message(&body_doc, "content"),
        "Plain answer.",
        "{body_doc:?}"
    );
}
