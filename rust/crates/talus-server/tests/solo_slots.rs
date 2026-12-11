//! The solo path's live telemetry over HTTP: a request that finds the engine to
//! itself streams on the solo leg, which feeds no slot's wires - `/slots` must
//! still answer with the leg's own live figures (on the row without an owner),
//! prefill while it reads and a decoding rate once tokens land, and every row
//! idle again when the leg ends.  The mock worker paces its T lines
//! (`TALUS_MOCK_TOKEN_PACE_MS`) so the windows exist to sample.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use talus_server::config::ServerConfig;
use talus_server::engine::{Engine, StdioSubprocessEngine};
use talus_server::json::JsonValue;
use talus_server::server::{ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

fn http_raw(port: u16, req: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, body) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let code: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    (code, body.to_string())
}

fn get_raw(port: u16, path: &str) -> String {
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    let (_, body) = http_raw(port, &req);
    body
}

fn get(port: u16, path: &str) -> JsonValue {
    JsonValue::parse(&get_raw(port, path)).unwrap_or(JsonValue::Null)
}

fn post(port: u16, path: &str, body: &str) -> (u16, String) {
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    http_raw(port, &req)
}

#[test]
fn a_solo_request_shows_its_live_decode_rate_on_slots() {
    let env = vec![("TALUS_MOCK_TOKEN_PACE_MS".to_string(), "150".to_string())];
    let e = StdioSubprocessEngine::spawn(
        env!("CARGO_BIN_EXE_talus-server"),
        &["--mock-stdio-worker".to_string()],
        &env,
        32768,
    )
    .unwrap();
    assert!(e.is_loaded());
    let cfg = ServerConfig {
        model_name: "qwen3.8-27b".to_string(),
        port: 0,
        ..Default::default()
    };
    let state = Arc::new(ServiceState::new(
        cfg,
        Arc::new(e) as Arc<dyn Engine>,
        ByteTokenizer::new(),
    ));
    let srv = TalusServer::bind(state).unwrap().start_background();
    let port = srv.port();

    // The request runs on its own thread; this one samples /slots while it decodes.
    let req_thread = std::thread::spawn(move || {
        post(
            port,
            "/v1/completions",
            r#"{"prompt":"abc","max_tokens":4,"temperature":0}"#,
        )
    });

    // The rates gate on 50ms of wall clock (the slot gauges' own law), so an
    // early sample can legitimately carry none: watch for the figures, do not
    // demand them from the first row seen.
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut saw_prefill_rate = false;
    let mut decode_sample: Option<JsonValue> = None;
    while Instant::now() < deadline && decode_sample.is_none() {
        if let Some(arr) = get(port, "/slots").as_array() {
            for s in arr {
                if !s.get_bool("is_processing").unwrap_or(false) {
                    continue;
                }
                // The read phase: the row wears the leg's consumed tokens.
                if s.get_str("status") == Some("prefill") {
                    assert!(s.get_usize("n_prompt_tokens").unwrap_or(0) > 0);
                    if s.get_f64("prompt_tps").is_some() {
                        saw_prefill_rate = true;
                    }
                }
                // The decode phase: a live rate the TUI's Performance row can sum.
                if s.get_str("status") == Some("decoding") {
                    let tps = s.get_f64("decode_tps").unwrap_or(0.0);
                    if tps > 0.0 && tps <= 1000.0 {
                        decode_sample = Some(s.clone());
                        break;
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    let (code, _) = req_thread.join().unwrap();
    assert_eq!(code, 200);
    assert!(saw_prefill_rate, "the solo leg's prefill rate never showed");
    let sample = decode_sample.expect("the solo leg's decode rate never showed");
    // The figures are the leg's own: tokens consumed for the read, generated
    // tokens counted from the first one.
    assert!(sample.get_usize("n_prompt_tokens").unwrap_or(0) > 0);
    assert!(sample.get_usize("gen_tokens").unwrap_or(0) >= 1);

    // The leg ended and its guard dropped: every row idle again, no stale rate.
    if let Some(arr) = get(port, "/slots").as_array() {
        for s in arr {
            assert!(!s.get_bool("is_processing").unwrap_or(false));
            assert!(s.get("decode_tps").map(JsonValue::is_null).unwrap_or(true));
        }
    }
}
