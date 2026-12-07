//! Regression tests for the connection-counter lifecycle (`open_connections`).
//!
//! Background: the server enforces a cap of `DEFAULT_MAX_CONNECTIONS` (64) on
//! concurrently held connection slots (`ConnSlot`, RAII-decremented). A leaked
//! slot — one whose connection thread never returns — sticks the counter at the
//! cap and makes every later request fail with "too many open connections" even
//! though the OS shows ~0 held sockets.
//!
//! These tests drive sustained load well past the cap — sequential, completed
//! streaming, and client-aborted streams — and assert the invariant that the
//! counter always returns to its baseline and that requests beyond the 64th are
//! served (never refused).
//!
//! NOTE: the counter is bumped on accept before the handler runs, so a request
//! always counts its own connection — the idle baseline read via `/health` is 1,
//! not 0. Tests record that baseline and assert the load returns to exactly it.
//!
//! NOTE: the mock engine completes generation promptly, so this exercises the
//! slot acquire/release lifecycle and abort reaping, not a truly hung engine
//! (which cannot be produced in mock mode). It is a guard against the counter
//! lifecycle regressing, and against the cap misfiring under sustained load.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

use talus_server::config::ServerConfig;
use talus_server::engine::ScriptedMockEngine;
use talus_server::json::JsonValue;
use talus_server::server::{ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

fn post(port: u16, path: &str, body: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to test server");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).unwrap();
    let text = String::from_utf8_lossy(&resp).to_string();
    let (head, payload) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head.to_string(), payload.to_string())
}

fn get(port: u16, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to test server");
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).unwrap();
    let text = String::from_utf8_lossy(&resp).to_string();
    let (head, payload) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, payload.to_string())
}

/// Current `open_connections` reported by `/health`, or 0 if unavailable.
fn open_connections(port: u16) -> usize {
    let (st, payload) = get(port, "/health");
    assert_eq!(st, 200);
    let v = JsonValue::parse(&payload).unwrap();
    v.get_usize("open_connections").unwrap_or(0)
}

/// Poll `/health` until the counter settles back to `baseline` (or `max_polls`).
/// Each poll is a full request round-trip, so this also yields wall-clock time
/// for aborted-connection handlers to be reaped. Returns the last observed value.
fn wait_counter_settles(port: u16, baseline: usize, max_polls: usize) -> usize {
    let mut val = open_connections(port);
    let mut n = 0;
    while val != baseline && n < max_polls {
        val = open_connections(port);
        n += 1;
    }
    val
}

/// Send a streaming request, then hang up without reading the response — a
/// client that aborts mid-stream. The server must notice the dead connection and
/// release its slot.
fn abort_stream(port: u16, path: &str, body: &str) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to test server");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    // Abort: shut down our write side and drop without reading the stream.
    let _ = stream.shutdown(std::net::Shutdown::Write);
}

fn start_mock_server() -> (Arc<ScriptedMockEngine>, talus_server::ServerHandle, u16) {
    let tok = ByteTokenizer::new();
    let eng = Arc::new(ScriptedMockEngine::with_tokenizer(
        tok.clone(),
        vec!["ok".to_string()],
        4096,
    ));
    let cfg = ServerConfig {
        port: 0,
        ..ServerConfig::default()
    };
    let state = Arc::new(ServiceState::new(cfg, eng.clone(), tok));
    let srv = TalusServer::bind(state).unwrap();
    let port = srv.port();
    let handle = srv.start_background();
    (eng, handle, port)
}

const CHAT_REQ: &str =
    r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":8}"#;
const STREAM_REQ: &str =
    r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":64,"stream":true}"#;

#[test]
fn counter_returns_to_baseline_across_many_sequential_requests() {
    let (_eng, mut handle, port) = start_mock_server();
    // The counter is bumped on accept (before the handler runs), so a request
    // always counts its own connection: the idle baseline read via /health is 1
    // (the probe's own connection), not 0. We record it and assert the load
    // returns to exactly this baseline.
    let baseline = open_connections(port);

    // 70 sequential requests — well past the 64 cap. If a slot leaked, later
    // requests would be refused instead of served.
    let mut i = 0;
    while i < 70 {
        let (st, _, _) = post(port, "/v1/chat/completions", CHAT_REQ);
        assert_eq!(st, 200);
        i += 1;
    }

    // Every ConnSlot was released: the counter settles back at baseline. The
    // last connection's slot is reaped asynchronously after its response is read,
    // so poll rather than sample once.
    let settled = wait_counter_settles(port, baseline, 100);
    assert_eq!(settled, baseline);
    handle.stop();
}

#[test]
fn requests_beyond_the_cap_are_served_not_refused() {
    let (_eng, mut handle, port) = start_mock_server();

    // Drive past the cap and confirm the 65th+ request still succeeds (200),
    // i.e. the cap does not misfire when slots are correctly released.
    let mut last = 0;
    let mut i = 0;
    while i < 80 {
        let (st, _, _) = post(port, "/v1/chat/completions", CHAT_REQ);
        assert_eq!(st, 200);
        last = st;
        i += 1;
    }
    assert_eq!(last, 200);
    handle.stop();
}

#[test]
fn counter_returns_to_baseline_with_aborted_streams() {
    let (_eng, mut handle, port) = start_mock_server();
    let baseline = open_connections(port);

    // 20 client-aborted streaming requests. Each dead connection must be reaped
    // and its slot released.
    let mut i = 0;
    while i < 20 {
        abort_stream(port, "/v1/chat/completions", STREAM_REQ);
        i += 1;
    }

    let settled = wait_counter_settles(port, baseline, 100);
    assert_eq!(settled, baseline);
    handle.stop();
}

#[test]
fn mixed_load_past_the_cap_keeps_counter_clean() {
    let (_eng, mut handle, port) = start_mock_server();
    let baseline = open_connections(port);

    // Interleave sequential, completed-streaming, and aborted-stream requests,
    // 90 total — past the cap on every path.
    let mut i = 0;
    while i < 90 {
        let kind = i % 3;
        if kind == 0 {
            let (st, _, _) = post(port, "/v1/chat/completions", CHAT_REQ);
            assert_eq!(st, 200);
        } else if kind == 1 {
            let (st, _, _) = post(port, "/v1/chat/completions", STREAM_REQ);
            assert_eq!(st, 200);
        } else {
            abort_stream(port, "/v1/chat/completions", STREAM_REQ);
        }
        i += 1;
    }

    let settled = wait_counter_settles(port, baseline, 100);
    assert_eq!(settled, baseline);
    handle.stop();
}
