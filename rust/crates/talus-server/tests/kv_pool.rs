//! Integration tests for `--kv-pool-tokens` and batched `StdioSubprocessEngine` in `talus-server`.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use talus_server::config::ServerConfig;
use talus_server::engine::{
    engine_err_from_text, Engine, EngineError, GenerateRequest, KvPoolMetrics, SamplingParams,
    ScriptedMockEngine, StdioSubprocessEngine, POOL_FULL_PREFIX, POOL_RETRY_S,
};
use talus_server::json::JsonValue;
use talus_server::server::{ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

const POOL_MSG: &str =
    "KV pool full: the decoding lanes hold all 524288 cells of --kv-pool-tokens; try again when one finishes";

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

fn has_retry_after(head: &str) -> Option<String> {
    head.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim()
            .eq_ignore_ascii_case("Retry-After")
            .then(|| v.trim().to_string())
    })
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

#[test]
fn error_mapping_and_pool_line_parse() {
    assert!(matches!(
        engine_err_from_text(POOL_MSG),
        EngineError::PoolFull(ref s) if s == POOL_MSG && s.starts_with(POOL_FULL_PREFIX)
    ));
    for other in ["bad request", "the KV pool is full", "kv pool full", ""] {
        assert!(
            matches!(engine_err_from_text(other), EngineError::InvalidRequest(_)),
            "{other}"
        );
    }
    let parsed = KvPoolMetrics::parse_pool_line("524288 507904 4096 0,8192,4096,0").unwrap();
    assert_eq!(parsed.cells, 524288);
    assert_eq!(parsed.free, 507904);
    assert_eq!(parsed.main, 4096);
    assert_eq!(parsed.slots, vec![0, 8192, 4096, 0]);
    assert_eq!(parsed.resident_mib, None);

    // The trailing `mib=` rides along; a malformed one is ignored, not fatal.
    let with_mib = KvPoolMetrics::parse_pool_line("524288 507904 4096 0,8192 mib=96").unwrap();
    assert_eq!(with_mib.resident_mib, Some(96));
    assert_eq!(with_mib.slots, vec![0, 8192]);
    let bad_mib = KvPoolMetrics::parse_pool_line("524288 507904 4096 - mib=oops").unwrap();
    assert_eq!(bad_mib.resident_mib, None);

    let empty = KvPoolMetrics::parse_pool_line("8192 8192 0 -").unwrap();
    assert_eq!(empty.slots, Vec::<i64>::new());
    assert!(KvPoolMetrics::parse_pool_line("8192").is_none());
    assert!(KvPoolMetrics::parse_pool_line("x y z -").is_none());
}

#[test]
fn pool_full_before_stream_returns_503_with_retry_after() {
    let (eng, mut handle, port) = start_mock_server();
    eng.set_next_error(Some(EngineError::PoolFull(POOL_MSG.to_string())), false);

    let chat_req = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":20}"#;
    let (st, head, body) = post(port, "/v1/chat/completions", chat_req);
    assert_eq!(st, 503, "{body}");
    assert_eq!(has_retry_after(&head).as_deref(), Some("10"));
    let v = JsonValue::parse(&body).unwrap();
    let err = v.get("error").unwrap();
    assert_eq!(err.get_str("code"), Some("kv_pool_full"));
    assert_eq!(err.get_str("type"), Some("server_error"));

    let anth_req = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":20}"#;
    let (st, head, body) = post(port, "/v1/messages", anth_req);
    assert_eq!(st, 503, "{body}");
    assert_eq!(has_retry_after(&head).as_deref(), Some("10"));
    let v = JsonValue::parse(&body).unwrap();
    assert_eq!(
        v.get("error").unwrap().get_str("code"),
        Some("kv_pool_full")
    );

    let resp_req = r#"{"model":"m","input":"hi","max_output_tokens":20}"#;
    let (st, head, body) = post(port, "/v1/responses", resp_req);
    assert_eq!(st, 503, "{body}");
    assert_eq!(has_retry_after(&head).as_deref(), Some("10"));
    let v = JsonValue::parse(&body).unwrap();
    assert_eq!(
        v.get("error").unwrap().get_str("code"),
        Some("kv_pool_full")
    );

    // Plain InvalidRequest stays 400 without Retry-After.
    eng.set_next_error(
        Some(EngineError::InvalidRequest(
            "something else refused it".to_string(),
        )),
        false,
    );
    let (st, head, body) = post(port, "/v1/chat/completions", chat_req);
    assert_eq!(st, 400, "{body}");
    assert_eq!(has_retry_after(&head), None);
    handle.stop();
}

#[test]
fn pool_full_mid_stream_emits_structured_error_events() {
    let (eng, mut handle, port) = start_mock_server();
    eng.set_next_error(Some(EngineError::PoolFull(POOL_MSG.to_string())), true);

    let (st, _, body) = post(
        port,
        "/v1/chat/completions",
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":20,"stream":true}"#,
    );
    assert_eq!(st, 200);
    assert!(body.contains(r#""code": "kv_pool_full""#), "{body}");
    assert!(
        body.contains(&format!(r#""retry_after": {POOL_RETRY_S}"#)),
        "{body}"
    );
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");

    let (st, _, body) = post(
        port,
        "/v1/messages",
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":20,"stream":true}"#,
    );
    assert_eq!(st, 200);
    assert!(body.contains("event: error"), "{body}");
    assert!(body.contains(r#""type": "overloaded_error""#), "{body}");

    let (st, _, body) = post(
        port,
        "/v1/responses",
        r#"{"model":"m","input":"hi","max_output_tokens":20,"stream":true}"#,
    );
    assert_eq!(st, 200);
    assert!(body.contains("response.failed"), "{body}");
    assert!(body.contains(r#""code": "kv_pool_full""#), "{body}");

    eng.set_next_error(
        Some(EngineError::InvalidRequest(
            "verify: layer 31 never rang".to_string(),
        )),
        true,
    );
    let (_, _, body) = post(
        port,
        "/v1/messages",
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":20,"stream":true}"#,
    );
    assert!(body.contains(r#""type": "api_error""#), "{body}");
    assert!(!body.contains("overloaded_error"), "{body}");
    handle.stop();
}

#[test]
fn truncated_flag_and_metrics_kv_pool() {
    let (eng, mut handle, port) = start_mock_server();
    eng.set_forced_finish(Some("pool".to_string()));

    let (st, _, body) = post(
        port,
        "/v1/chat/completions",
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":20}"#,
    );
    assert_eq!(st, 200, "{body}");
    let v = JsonValue::parse(&body).unwrap();
    let ch0 = &v.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(ch0.get_str("finish_reason"), Some("length"));
    assert_eq!(v.get_bool("truncated"), Some(true));

    let (st, _, body) = post(
        port,
        "/v1/chat/completions",
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":20,"stream":true}"#,
    );
    assert_eq!(st, 200);
    assert!(body.contains(r#""truncated": true"#), "{body}");

    eng.set_forced_finish(Some("stop".to_string()));
    let (st, _, body) = post(
        port,
        "/v1/chat/completions",
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":20}"#,
    );
    assert_eq!(st, 200);
    let v = JsonValue::parse(&body).unwrap();
    assert!(v.get("truncated").is_none());

    eng.set_kv_pool(Some(KvPoolMetrics {
        cells: 8192,
        free: 4096,
        main: 4096,
        slots: vec![0, 0],
        resident_mib: None,
    }));
    let (st, body) = get(port, "/metrics");
    assert_eq!(st, 200);
    let v = JsonValue::parse(&body).unwrap();
    assert_eq!(
        v.get("live")
            .and_then(|l| l.get("kv_pool"))
            .and_then(|p| p.get_i64("free")),
        Some(4096)
    );

    eng.set_kv_pool(None);
    let (st, body) = get(port, "/metrics");
    assert_eq!(st, 200);
    let v = JsonValue::parse(&body).unwrap();
    assert!(v.get("live").and_then(|l| l.get("kv_pool")).is_none());
    handle.stop();
}

#[test]
fn config_parses_parallel_and_kv_pool_args() {
    let val = JsonValue::parse(
        r#"{
            "parallel": 4,
            "args": ["--kv-resident", "1024", "--kv-pool-tokens", "65536"]
        }"#,
    )
    .unwrap();
    let cfg = ServerConfig::from_json(&val).unwrap();
    assert_eq!(cfg.n_parallel, 4);
    assert!(cfg.engine_args.windows(2).any(|w| w == ["--batch", "4"]));
    assert!(cfg
        .engine_args
        .windows(2)
        .any(|w| w == ["--kv-pool-tokens", "65536"]));

    let cli_cfg = ServerConfig::parse_cli_args([
        "--batch",
        "3",
        "--kv-resident",
        "1024",
        "--kv-pool-tokens",
        "32768",
        "--kv-idle-evict",
        "120",
    ])
    .unwrap();
    assert_eq!(cli_cfg.n_parallel, 3);
    assert!(cli_cfg
        .engine_args
        .windows(2)
        .any(|w| w == ["--kv-pool-tokens", "32768"]));
    assert!(cli_cfg
        .engine_args
        .windows(2)
        .any(|w| w == ["--kv-idle-evict", "120"]));
}

#[test]
fn stdio_subprocess_batched_bgen_pool_and_truncation() {
    let script = r#"
import sys
print("INFO batch_slots=2 slot_cache=1", flush=True)
print("READY 4096 151645", flush=True)
print("POOL 524288 524288 0 0,0", flush=True)
first = True
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("GEN "):
        print("PP 1 1 1.0 1000.0", flush=True)
        print("T 65", flush=True)
        print("DONE 1 1 1.0 1.0 length 0 0 0", flush=True)
    elif line.startswith("BGEN "):
        parts = line.split()
        slot = int(parts[1])
        if first:
            first = False
            print("POOL 524288 516096 4096 4096,0", flush=True)
            print("PP 1 1 1.0 1000.0", flush=True)
            print("T 66", flush=True)
            print("DONE 1 1 1.0 1.0 length 0 0 0", flush=True)
            print(f"BADM {slot} 1", flush=True)
            print(f"BT {slot} 67", flush=True)
            print("POOL 524288 524288 0 0,0", flush=True)
            print(f"BDONE {slot} 2 pool 12.5", flush=True)
        else:
            print("ERR KV pool full: the decoding lanes hold all 524288 cells of --kv-pool-tokens; try again when one finishes", flush=True)
"#;

    let engine = StdioSubprocessEngine::spawn(
        "python3",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        &[],
        4096,
    )
    .expect("spawn python batch mock");
    assert_eq!(engine.total_slots(), 2);

    let deadline = Instant::now() + Duration::from_secs(2);
    while engine.kv_pool().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        engine.kv_pool(),
        Some(KvPoolMetrics {
            cells: 524288,
            free: 524288,
            main: 0,
            slots: vec![0, 0],
            resident_mib: None,
        })
    );

    // Note: solo GEN runs when alone & max_new > 1; max_new = 1 goes straight to BGEN.
    let req1 = GenerateRequest {
        prompt_ids: vec![1, 2, 3],
        max_new_tokens: 1,
        sampling: SamplingParams::default(),
        stop_tokens: Vec::new(),
        stop_strings: Vec::new(),
        embeddings: None,
        img_keys: None,
        raw_frame: None,
        lens: Vec::new(),
        img_px: None,
        vid_keys: None,
        vid_frames: None,
        vid_pad: None,
    };
    let mut toks = Vec::new();
    let t = engine
        .generate(
            &req1,
            Arc::new(AtomicBool::new(false)),
            &mut |id| {
                toks.push(id);
                true
            },
            &mut |_, _| {},
        )
        .expect("first BGEN request");
    assert_eq!(toks, vec![66, 67]);
    assert_eq!(t.finish_reason, "pool");
    assert!(t.truncated);

    // Second BGEN request gets ERR KV pool full -> EngineError::PoolFull
    let err = engine
        .generate(
            &req1,
            Arc::new(AtomicBool::new(false)),
            &mut |_| true,
            &mut |_, _| {},
        )
        .unwrap_err();
    assert!(matches!(err, EngineError::PoolFull(_)), "{err:?}");
    engine.shutdown();
}

#[test]
fn slot_waiters_count_as_waiting_until_claimed_and_admit_in_fifo_order() {
    // 1-slot engine with slot_prefill=1. Request 1 holds the slot while requests 2 and 3
    // queue in reserve_slot_no_proc: running ("in engine") must stay 1 and waiting 2,
    // and requests 2 and 3 must enter the slot in strict FIFO arrival order.
    let script = r#"
import sys, time
print("INFO batch_slots=1 slot_cache=1 slot_prefill=1", flush=True)
print("READY 8192 151645", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("BPREFILL "):
        parts = line.split()
        slot = int(parts[1])
        ids = parts[-1]
        tok = int(ids.split(",")[0])
        print(f"BPRESUME {slot} 0", flush=True)
        time.sleep(0.15)
        print(f"BPT {slot} {tok}", flush=True)
        print(f"BPDONE {slot} 1100 10.0 1.0 length 0 1100", flush=True)
        print(f"BPADMIT {slot} 0", flush=True)
"#;
    let engine = Arc::new(
        StdioSubprocessEngine::spawn(
            "python3",
            &["-u".to_string(), "-c".to_string(), script.to_string()],
            &[],
            8192,
        )
        .expect("spawn python slot_prefill mock"),
    );
    let cfg = ServerConfig {
        port: 0,
        n_parallel: 1,
        ..ServerConfig::default()
    };
    let state = Arc::new(ServiceState::new(
        cfg,
        Arc::clone(&engine) as Arc<dyn Engine>,
        ByteTokenizer::new(),
    ));
    let srv = TalusServer::bind(Arc::clone(&state)).unwrap();
    let port = srv.port();
    let mut handle = srv.start_background();

    let send_prompt = |len: usize| {
        let prompt: Vec<u32> = (0..len as u32).collect();
        let ids_json = prompt
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let body = format!(
            "{{\"prompt\":[{ids_json}],\"max_tokens\":1,\"stream\":false,\"temperature\":0.0}}"
        );
        std::thread::spawn(move || post(port, "/v1/completions", &body))
    };

    let h1 = send_prompt(1100);
    let deadline = Instant::now() + Duration::from_secs(2);
    while state.queue_counts().0 < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let h2 = send_prompt(1101);
    while state
        .running_requests
        .load(std::sync::atomic::Ordering::SeqCst)
        < 2
        && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(2));
    }
    // Give req 2 a brief moment to enter reserve_slot_no_proc's FIFO wait queue before req 3 arrives.
    std::thread::sleep(Duration::from_millis(20));
    let h3 = send_prompt(1102);
    while state
        .running_requests
        .load(std::sync::atomic::Ordering::SeqCst)
        < 3
        && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(2));
    }
    std::thread::sleep(Duration::from_millis(20));

    let (running, waiting) = state.queue_counts();
    assert_eq!(
        running, 1,
        "only the slot-owning request should be in engine"
    );
    assert_eq!(
        waiting, 2,
        "both slot-waiting requests should count as waiting"
    );

    let (st1, _, _) = h1.join().unwrap();
    let (st2, _, _) = h2.join().unwrap();
    let (st3, _, _) = h3.join().unwrap();
    assert_eq!((st1, st2, st3), (200, 200, 200));

    let (mst, mbody) = get(port, "/metrics");
    assert_eq!(mst, 200);
    let mv = JsonValue::parse(&mbody).unwrap();
    assert_eq!(mv.get("live").and_then(|l| l.get_i64("running")), Some(0));
    assert_eq!(mv.get("live").and_then(|l| l.get_i64("waiting")), Some(0));
    let reqs = mv.get("requests").and_then(|r| r.as_array()).unwrap();
    let lens: Vec<Option<i64>> = reqs.iter().map(|r| r.get_i64("prompt_tokens")).collect();
    // Most recent first in /metrics history: req 3 (1102), then req 2 (1101), then req 1 (1100).
    assert_eq!(lens, vec![Some(1102), Some(1101), Some(1100)]);
    handle.stop();
}
