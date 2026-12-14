//! The embedded web UI's second listener (`web_port`): static assets served without auth, everything
//! else falling through to this process's API handling with the usual auth rules, and `web_chat: false`
//! refusing generation endpoints on the web port only.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

use talus_server::config::ServerConfig;
use talus_server::engine::ScriptedMockEngine;
use talus_server::json::JsonValue;
use talus_server::server::{ServerHandle, ServiceState, TalusServer};
use talus_server::tokenizer::ByteTokenizer;

/// One raw HTTP/1.1 exchange: status code, response headers (lowercased), and the body as text.
fn raw(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
    auth: Option<&str>,
) -> (u16, String, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let b = body.unwrap_or("");
    let key = auth
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{key}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let headers = head
        .lines()
        .skip(1)
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect::<Vec<_>>();
    (
        code,
        headers.into_iter().fold(String::new(), |mut acc, (k, v)| {
            acc.push_str(&format!("{k}: {v}\n"));
            acc
        }),
        payload.to_string(),
    )
}

fn start(mut cfg: ServerConfig) -> ServerHandle {
    if std::env::var("STRATA_API_KEY").is_ok() {
        // the environment would demand a key this test client does not know about
        cfg.api_key = None;
    }
    let engine = ScriptedMockEngine::with_scripts(vec!["Hello there, this is a mock.".to_string()]);
    let state = Arc::new(ServiceState::new(
        cfg,
        Arc::new(engine),
        ByteTokenizer::new(),
    ));
    TalusServer::bind(state).unwrap().start_background()
}

fn web_cfg(api_key: Option<&str>, web_chat: bool) -> ServerConfig {
    ServerConfig {
        model_name: "qwen3.8-27b".to_string(),
        port: 0,
        web_port: Some(0), // OS assigns; the real address comes back from the handle
        api_key: api_key.map(str::to_string),
        web_chat,
        ..Default::default()
    }
}

const CHAT_BODY: &str = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":64}"#;

#[test]
fn assets_serve_without_auth_and_traversal_misses() {
    if std::env::var("STRATA_API_KEY").is_ok() {
        return; // an env key would make even the asset checks ambiguous
    }
    let mut srv = start(web_cfg(Some("secret123"), true));
    let web = srv.web_addr().expect("web port configured").port();

    let (code, headers, body) = raw(web, "GET", "/", None, None);
    assert_eq!(code, 200);
    assert!(
        headers.contains(&"content-type: text/html; charset=utf-8".to_string()),
        "{headers}"
    );
    assert!(
        body.contains("<html") || body.contains("<!doctype"),
        "index.html not served"
    );

    let (code, headers, _) = raw(web, "GET", "/app.js", None, None);
    assert_eq!(code, 200);
    assert!(
        headers.contains(&"content-type: text/javascript; charset=utf-8".to_string()),
        "{headers}"
    );

    // Exact-match lookup: crafted paths are misses, never filesystem semantics. With an API key set,
    // the miss falls through to the API pipeline, which refuses unauthenticated routes with 401 --
    // either way, no asset content and never a 2xx.
    for p in [
        "/../serve/server.py",
        "/..%2Fserver.py",
        "/index.html/../../etc/passwd",
    ] {
        let (code, _, body) = raw(web, "GET", p, None, None);
        assert_ne!(code, 200, "{p} resolved");
        assert!(
            !body.contains("serve") && !body.contains("root:"),
            "{p} leaked content"
        );
    }
    srv.stop();
}

#[test]
fn web_port_forwards_api_with_the_usual_auth() {
    let mut srv = start(web_cfg(Some("secret123"), true));
    let web = srv.web_addr().unwrap().port();

    let (code, _, _) = raw(web, "GET", "/v1/talus/status", None, None);
    assert_eq!(
        code, 401,
        "unauthenticated API on the web port must be refused"
    );

    let (code, _, body) = raw(web, "GET", "/v1/talus/status", None, Some("secret123"));
    assert_eq!(code, 200);
    let st = JsonValue::parse(&body).unwrap();
    assert_eq!(st.get("service").and_then(|v| v.as_str()), Some("talus"));

    // The main port keeps its own identical rules.
    let (code, _, _) = raw(
        srv.port(),
        "GET",
        "/v1/talus/status",
        None,
        Some("secret123"),
    );
    assert_eq!(code, 200);
    srv.stop();
}

#[test]
fn no_web_chat_refuses_generation_on_the_web_port_only() {
    let mut srv = start(web_cfg(Some("secret123"), false));
    let web = srv.web_addr().unwrap().port();

    // Refused before any engine work, with a clear error -- on the web port...
    let (code, _, body) = raw(
        web,
        "POST",
        "/v1/chat/completions",
        Some(CHAT_BODY),
        Some("secret123"),
    );
    assert_eq!(code, 403);
    assert!(body.contains("chat is disabled"), "{body}");

    // ...while monitoring and the main port's generation both keep working.
    let (code, _, _) = raw(web, "GET", "/v1/talus/status", None, Some("secret123"));
    assert_eq!(code, 200);
    let (code, _, body) = raw(
        srv.port(),
        "POST",
        "/v1/chat/completions",
        Some(CHAT_BODY),
        Some("secret123"),
    );
    assert_ne!(code, 403, "the main port must not inherit web_chat: false");
    assert!(body.contains("Hello there"), "{body}");
    srv.stop();
}

#[test]
fn default_config_opens_no_web_port() {
    let mut srv = start(ServerConfig {
        model_name: "qwen3.8-27b".to_string(),
        port: 0,
        ..Default::default()
    });
    assert!(srv.web_addr().is_none());
    let (code, _, _) = raw(srv.port(), "GET", "/", None, None);
    // The API port has no asset serving: "/" is an unknown API route.
    assert_eq!(code, 404);
    srv.stop();
}
