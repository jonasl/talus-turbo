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

fn http(port: u16, body: &str) -> (u16, JsonValue) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let code = resp.split_whitespace().nth(1).unwrap().parse().unwrap();
    let (_head, payload) = resp.split_once("\r\n\r\n").unwrap();
    (code, JsonValue::parse(payload).unwrap_or(JsonValue::Null))
}

fn start(repair: bool, scripts: Vec<String>) -> ServerHandle {
    let tok = ByteTokenizer::new();
    let engine = ScriptedMockEngine::with_scripts(scripts);
    let mut cfg = ServerConfig {
        model_name: "think-repair".to_string(),
        port: 0,
        ..Default::default()
    };
    cfg.think_repair = repair;
    let state = Arc::new(ServiceState::new(cfg, Arc::new(engine), tok));
    TalusServer::bind(state).unwrap().start_background()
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

fn fence_scripts() -> Vec<String> {
    // A registered special (`<|t|>`, the think-close alias) landing
    // mid-thinking, end of sequence in the same breath. No spare `<`:
    // the byte tokenizer's specials lookahead eats one.
    vec![
        "Computing: ```\n<|t|><|im_end|>".to_string(),
        "The answer is forty-two.".to_string(),
    ]
}

/// The broken shape: end of sequence inside the thought, no closer. The
/// repair refeeds the ender as text with the thought still open, and the
/// second pass finishes the answer.
#[test]
fn writeback_finishes_a_thought_the_model_cut_short() {
    let srv = start(true, death_scripts());
    let (code, body) = http(srv.port(), THINKING);
    assert_eq!(code, 200, "{body:?}");
    let content = message(&body, "content");
    let reasoning = message(&body, "reasoning_content");
    assert!(
        content.contains("forty-two"),
        "the repair left the answer undone: {body:?}"
    );
    assert!(
        !content.contains("</think>"),
        "the write-back's closer text leaked to the answer: {content:?}"
    );
    assert!(
        !reasoning.contains("<|im_end|>"),
        "the written-back ender leaked to reasoning: {reasoning:?}"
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
}

/// The death's tool-call twin: the turn dies unclosed, and what emerges
/// on top of the repair is a call, not prose.
fn call_death_scripts() -> Vec<String> {
    // The death above, but the continuation the repair buys reaches
    // for the tool call the thought had been building toward. Qwen
    // XML in split-tag pieces: the transport cannot carry a close
    // tag whole, and neither can a byte-token roundtrip of "<|..|>"
    // text carrying an unregistered special.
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
/// repair reopens it, and what emerges on top of the repair is not
/// prose but a structured call. The hand-over must keep its shape:
/// `finish_reason: "tool_calls"`, parsed arguments, the call markup
/// nowhere in the content channel.
#[test]
fn a_repaired_turn_still_hands_over_its_tool_call() {
    let srv = start(true, call_death_scripts());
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
}

/// The same death without the flag: the forced continuation answers, and
/// the report reflects the final pass — a rescued turn reports nothing,
/// while `thinking_continuations` stays the fingerprint of the forced
/// path the repair never touches.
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

/// A closer landing mid-thinking with end of sequence behind it: the
/// legacy report rides the flipped-state clause into its forced path,
/// while the guard takes the same death through swap and write-back.
/// The wire distinguishes them: the forced path signs itself with
/// `thinking_continuations`, the repairs leave that field absent.
#[test]
fn a_mid_thinking_closer_dies_seen_by_both_remedies() {
    let srv = start(false, fence_scripts());
    let (code, body) = http(srv.port(), THINKING);
    assert_eq!(code, 200, "{body:?}");
    assert_eq!(
        body.get_usize("thinking_continuations"),
        Some(1),
        "the legacy forced path did not run: {body:?}"
    );
    assert!(
        message(&body, "content").contains("forty-two"),
        "the legacy continuation stopped at the fence: {body:?}"
    );

    let srv = start(true, fence_scripts());
    let (_, body) = http(srv.port(), THINKING);
    assert!(
        message(&body, "content").contains("forty-two"),
        "the guard left the fenced death unburied: {body:?}"
    );
    assert_eq!(
        body.get_usize("thinking_continuations"),
        None,
        "the guard's rescue wore the continuation's clothes: {body:?}"
    );
}
