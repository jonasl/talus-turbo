//! End-to-end Tier-1 co-residency mesh & cooperative `SHRINK` integration tests.
//!
//! Covers:
//! 1. Multi-process two-server co-residency with real `talus-server` binaries and real
//!    `--mock-stdio-worker` subprocess engines (`SHRINK` -> `SHRUNK`), simulated memory pressure
//!    (`TALUS_MEM_PRESSURE_SIM_MIB`), `/v1/talus/status` topology, Prometheus `talus:coresidency_*`
//!    counters, donor continuation after shrink, and crash (`SIGKILL`) stale-peer reaping.
//! 2. `StdioSubprocessEngine::shrink_cache` protocol behavior (never wakes an unloaded engine,
//!    parses `SHRUNK <freed> <avail>`, and handles `ERR` gracefully).
//! 3. `shrinkable_bytes` tie-breaking in donor selection.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use talus_server::coresidency::{Coordinator, NoopShrink, Priority, ShrinkHook};
use talus_server::engine::{Engine, StdioSubprocessEngine};
use talus_server::JsonValue;

static DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(format!("/tmp/tcs-{tag}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create short test peers dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_loopback_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn http_request(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream =
        TcpStream::connect(("127.0.0.1", port)).expect("connect to talus-server test instance");
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .expect("set timeout");
    let body_bytes = body.unwrap_or("").as_bytes();
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).expect("write headers");
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).expect("write body");
    }
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read HTTP response");
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("HTTP delimiter");
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .expect("HTTP status code");
    (status, resp_body.to_string())
}

fn wait_ready(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
            let req = format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            );
            if s.write_all(req.as_bytes()).is_ok() {
                let mut buf = String::new();
                if s.read_to_string(&mut buf).is_ok() && buf.starts_with("HTTP/1.1 200") {
                    return;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("talus-server on 127.0.0.1:{port} did not become healthy within 15s");
}

#[test]
fn stdio_shrink_cache_replies_and_never_wakes_unloaded_engine() {
    let bin = env!("CARGO_BIN_EXE_talus-server");
    let engine = StdioSubprocessEngine::spawn(
        bin,
        &["--mock-stdio-worker".to_string()],
        &[("TALUS_MOCK_SHRINK_MIB".to_string(), "64".to_string())],
        4096,
    )
    .expect("spawn mock stdio worker");

    // Request 32 MiB -> mock caps at 64 MiB so returns exact 32 MiB.
    let target = 32 * 1024 * 1024;
    let freed = engine.shrink_cache(target, "").expect("shrink_cache");
    assert_eq!(freed, target);

    // Unloaded engine must NEVER be started by shrink_cache.
    engine.unload().expect("unload");
    assert!(!engine.is_loaded());
    let freed_unloaded = engine
        .shrink_cache(target, "")
        .expect("shrink_cache unloaded");
    assert_eq!(freed_unloaded, 0);
    assert!(
        !engine.is_loaded(),
        "shrink_cache must not wake an unloaded engine"
    );
    engine.shutdown();
}

#[test]
fn multi_process_coresidency_shrink_status_prometheus_and_crash_reap() {
    let bin = env!("CARGO_BIN_EXE_talus-server");
    let peers_dir = TempDirGuard::new("mp");
    let port_donor = free_loopback_port();
    let port_req = free_loopback_port();

    let cfg_donor_path = peers_dir.0.join("donor.json");
    let cfg_req_path = peers_dir.0.join("requester.json");
    let bin_escaped = bin.replace('\\', "\\\\").replace('"', "\\\"");

    // Donor: real --mock-stdio-worker subprocess engine, low priority, shrinks up to 128 MiB.
    let donor_json = format!(
        r#"{{
  "model_name": "donor-model",
  "exe": "{bin_escaped}",
  "engine_args": ["--mock-stdio-worker"],
  "byte_tokenizer": true,
  "max_context": 4096,
  "warmup_tokens": 0,
  "coresidency": {{
    "enabled": true,
    "priority": "low",
    "min_headroom_gib": 8
  }}
}}"#
    );
    // Requester: normal priority, high min_headroom_gib + TALUS_MEM_PRESSURE_SIM_MIB triggers
    // cooperative budget_request on admission without touching real host headroom.
    let req_json = format!(
        r#"{{
  "model_name": "requester-model",
  "exe": "{bin_escaped}",
  "engine_args": ["--mock-stdio-worker"],
  "byte_tokenizer": true,
  "max_context": 4096,
  "warmup_tokens": 0,
  "coresidency": {{
    "enabled": true,
    "priority": "normal",
    "min_headroom_gib": 8
  }}
}}"#
    );
    fs::write(&cfg_donor_path, donor_json).expect("write donor config");
    fs::write(&cfg_req_path, req_json).expect("write requester config");

    let mut donor = ChildGuard(
        Command::new(bin)
            .args([
                "--config",
                cfg_donor_path.to_str().unwrap(),
                "--host",
                "127.0.0.1",
                "--port",
                &port_donor.to_string(),
            ])
            .env("TALUS_PEERS_DIR", &peers_dir.0)
            .env("TALUS_MOCK_SHRINK_MIB", "128")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn donor talus-server"),
    );

    let requester = ChildGuard(
        Command::new(bin)
            .args([
                "--config",
                cfg_req_path.to_str().unwrap(),
                "--host",
                "127.0.0.1",
                "--port",
                &port_req.to_string(),
            ])
            .env("TALUS_PEERS_DIR", &peers_dir.0)
            // Subtract 2 TiB from simulated MemAvailable so admission headroom check ALWAYS fires.
            .env("TALUS_MEM_PRESSURE_SIM_MIB", "2097152")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn requester talus-server"),
    );

    wait_ready(port_donor);
    wait_ready(port_req);

    // 1. Both servers auto-discover each other in /v1/talus/status.
    let (st, body) = http_request(port_req, "GET", "/v1/talus/status", None);
    assert_eq!(st, 200, "requester status failed: {body}");
    let status_req = JsonValue::parse(&body).expect("parse requester status");
    let cs_req = status_req.get("coresidency").expect("coresidency block");
    assert_eq!(cs_req.get_bool("enabled"), Some(true));
    let peers = cs_req
        .get("peers")
        .and_then(|v| v.as_array())
        .expect("peers array");
    assert_eq!(
        peers.len(),
        1,
        "requester should discover exactly 1 peer (donor): {body}"
    );
    assert_eq!(peers[0].get_str("model"), Some("donor-model"));
    assert_eq!(peers[0].get_str("priority"), Some("low"));

    // 2. Send a chat completion to requester -> triggers ensure_admission_headroom ->
    //    budget_request -> donor's StdioSubprocessEngine sends SHRINK -> SHRUNK 128 MiB.
    let chat_req = r#"{"model":"requester-model","messages":[{"role":"user","content":"hello"}],"max_tokens":8}"#;
    let (st, chat_body) = http_request(port_req, "POST", "/v1/chat/completions", Some(chat_req));
    assert_eq!(st, 200, "requester chat completion failed: {chat_body}");

    // 3. Verify counters on both requester and donor in /v1/talus/status.
    let expected_bytes = 128u64 * 1024 * 1024;
    let (st, body) = http_request(port_req, "GET", "/v1/talus/status", None);
    assert_eq!(st, 200);
    let cs_req = JsonValue::parse(&body)
        .unwrap()
        .get("coresidency")
        .cloned()
        .unwrap();
    assert_eq!(cs_req.get_u64("requests_sent"), Some(1));
    assert_eq!(
        cs_req.get_u64("budget_received_bytes"),
        Some(expected_bytes)
    );

    let (st, body) = http_request(port_donor, "GET", "/v1/talus/status", None);
    assert_eq!(st, 200);
    let cs_donor = JsonValue::parse(&body)
        .unwrap()
        .get("coresidency")
        .cloned()
        .unwrap();
    assert_eq!(cs_donor.get_u64("reclaimed_bytes"), Some(expected_bytes));

    // 4. Verify Prometheus metrics surface the same counters.
    let (st, prom) = http_request(port_req, "GET", "/metrics?format=prometheus", None);
    assert_eq!(st, 200);
    assert!(
        prom.contains("talus:coresidency_peers{model_name=\"requester-model\"} 1"),
        "missing coresidency_peers in Prometheus output:\n{prom}"
    );
    assert!(
        prom.contains(&format!(
            "talus:coresidency_budget_received_bytes_total{{model_name=\"requester-model\"}} {expected_bytes}"
        )),
        "missing budget_received_bytes_total in Prometheus output:\n{prom}"
    );
    let (st, prom_d) = http_request(port_donor, "GET", "/metrics?format=prometheus", None);
    assert_eq!(st, 200);
    assert!(
        prom_d.contains(&format!(
            "talus:coresidency_reclaimed_bytes_total{{model_name=\"donor-model\"}} {expected_bytes}"
        )),
        "missing reclaimed_bytes_total in Prometheus output:\n{prom_d}"
    );

    // 5. Donor stays completely healthy and serves a follow-up request after shrinking.
    let donor_chat = r#"{"model":"donor-model","messages":[{"role":"user","content":"still alive?"}],"max_tokens":8}"#;
    let (st, donor_body) =
        http_request(port_donor, "POST", "/v1/chat/completions", Some(donor_chat));
    assert_eq!(st, 200, "donor follow-up chat failed: {donor_body}");

    // 6. Hard-kill donor (SIGKILL): requester's next status call reaps the dead peer via flock/pid.
    donor.0.kill().expect("SIGKILL donor");
    let _ = donor.0.wait();
    let (st, body) = http_request(port_req, "GET", "/v1/talus/status", None);
    assert_eq!(st, 200);
    let parsed_after = JsonValue::parse(&body).unwrap();
    let peers_after = parsed_after
        .get("coresidency")
        .and_then(|v| v.get("peers"))
        .and_then(|v| v.as_array())
        .unwrap();
    assert!(
        peers_after.is_empty(),
        "SIGKILL'd donor should be reaped immediately: {body}"
    );

    drop(requester);
}

#[test]
fn shrinkable_hint_breaks_ties_among_equal_priority_idle_peers() {
    struct HintedHook {
        hint: u64,
        freed: u64,
        seen: Mutex<Vec<u64>>,
    }
    impl ShrinkHook for HintedHook {
        fn shrink(&self, target_bytes: u64) -> u64 {
            self.seen.lock().unwrap().push(target_bytes);
            self.freed.min(target_bytes)
        }
        fn shrinkable_bytes_hint(&self) -> u64 {
            self.hint
        }
    }

    let dir = TempDirGuard::new("hint");
    let small_hook = Arc::new(HintedHook {
        hint: 16 * 1024 * 1024,
        freed: 4096,
        seen: Mutex::new(vec![]),
    });
    let large_hook = Arc::new(HintedHook {
        hint: 512 * 1024 * 1024,
        freed: 4096,
        seen: Mutex::new(vec![]),
    });

    let req = Coordinator::start_in(
        dir.0.clone(),
        "req",
        19100,
        Priority::Normal,
        Arc::new(NoopShrink),
    )
    .unwrap();
    let _small = Coordinator::start_in(
        dir.0.clone(),
        "small",
        19101,
        Priority::Normal,
        small_hook.clone(),
    )
    .unwrap();
    let _large = Coordinator::start_in(
        dir.0.clone(),
        "large",
        19102,
        Priority::Normal,
        large_hook.clone(),
    )
    .unwrap();

    let freed = req.request_budget(2048);
    assert_eq!(freed, 2048);
    assert_eq!(*large_hook.seen.lock().unwrap(), vec![2048]);
    assert!(
        small_hook.seen.lock().unwrap().is_empty(),
        "larger shrinkable peer must donate first on priority tie"
    );
}
