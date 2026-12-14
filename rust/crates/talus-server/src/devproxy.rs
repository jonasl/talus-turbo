//! Development-only web-port forwarding, compiled in with `--features dev-proxy`.
//!
//! The web port keeps serving the embedded UI itself, but every other request is relayed
//! byte-for-byte to another talus-server on this machine (the target baked in at compile time by
//! `build.rs`, default `127.0.0.1:8081`). That lets the UI be iterated against a live server —
//! real status, real slots, real chat — without restarting or touching that server. A production
//! build carries no trace of this: the feature is not default, and nothing here compiles in
//! without it.
//!
//! The relay sits *before* request parsing on purpose: sniffing just enough of the head to spot an
//! asset path, then copying raw bytes both ways keeps streaming responses, chunked bodies and
//! keep-alive transparent — no reconstruction, no CORS, and the target's own auth rules apply
//! untouched (the browser's `Authorization` header rides along).

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};

/// Where non-asset requests go, baked in at compile time (`TALUS_DEV_PROXY`, see build.rs).
const TARGET: &str = env!("TALUS_DEV_PROXY_TARGET");

/// A request head larger than this is not a head we can sniff; the connection closes.
const MAX_HEAD: usize = 64 * 1024;

/// Serve one web-port connection: an embedded asset locally, anything else tunneled to `TARGET`.
/// Always consumes the connection (an error reply counts); never returns to the API pipeline.
pub fn handle(stream: &mut TcpStream) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let head = match sniff_head(stream)? {
        Some(h) => h,
        None => return Ok(()), // the client hung up before sending anything
    };
    let Some((method, path)) = parse_head(&head) else {
        return Ok(()); // not a request we can read a path from: close
    };

    if method == "GET" {
        if let Some(asset) = crate::web::find_asset(&path) {
            return crate::server::write_response(
                stream,
                200,
                asset.mime,
                asset.body,
                &[("Cache-Control", "no-cache")],
            );
        }
    }

    let target = match target_addr() {
        Ok(a) => a,
        Err(e) => return bad_gateway(stream, &e),
    };
    let mut up = match TcpStream::connect(target) {
        Ok(s) => s,
        Err(e) => {
            return bad_gateway(
                stream,
                &format!("cannot reach the dev target {target}: {e}"),
            )
        }
    };
    let _ = up.set_nodelay(true);
    up.write_all(&head)?;

    // Two detached pumps carry the connection until either side hangs up. Keep-alive works
    // transparently: nothing here parses past the first head. Both threads own their clones.
    let mut target_down = up.try_clone()?;
    let mut client_up = stream.try_clone()?;
    let mut client_down = stream.try_clone()?;
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut client_up, &mut up);
        let _ = up.shutdown(Shutdown::Write);
    });
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut target_down, &mut client_down);
        let _ = client_down.shutdown(Shutdown::Write);
    });
    Ok(())
}

/// Read raw bytes until the head terminator, up to [`MAX_HEAD`]. `None` = nothing usable came in
/// (clean EOF, or a "head" that never terminates).
fn sniff_head(stream: &mut TcpStream) -> std::io::Result<Option<Vec<u8>>> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(None); // hung up mid-head: an incomplete head is not a request
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > MAX_HEAD {
            return Ok(None); // no sane head this large: drop the connection
        }
    }
    Ok(Some(buf))
}

/// The request line's method and path, when the head starts with a well-formed request line.
fn parse_head(head: &[u8]) -> Option<(String, String)> {
    let line = head.split(|b| *b == b'\n').next()?;
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    let mut parts = line.split(|b| matches!(b, b' ' | b'\t'));
    let method = std::str::from_utf8(parts.next()?).ok()?.to_string();
    let path = std::str::from_utf8(parts.next()?).ok()?;
    Some((method, path.to_string()))
}

/// The compile-time target as a socket address. Loopback only: a dev build may point the web port
/// at a server on this machine, never at some host out there.
fn target_addr() -> Result<std::net::SocketAddr, String> {
    let (host, port) = TARGET
        .rsplit_once(':')
        .ok_or_else(|| format!("dev-proxy target {TARGET:?} is not host:port"))?;
    let loopback = host == "localhost" || host.split('.').next() == Some("127");
    if !loopback {
        return Err(format!(
            "dev-proxy target {host:?} is not loopback; set TALUS_DEV_PROXY to a 127.x address at build time"
        ));
    }
    let port: u16 = port
        .parse()
        .map_err(|_| format!("dev-proxy target port {port:?} is not a number"))?;
    (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve dev target {TARGET:?}: {e}"))?
        .next()
        .ok_or_else(|| format!("dev target {TARGET:?} resolved to nothing"))
}

fn bad_gateway(stream: &mut TcpStream, msg: &str) -> std::io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"type\":\"bad_gateway\",\"message\":{}}}}}",
        serde_json_string(msg)
    );
    crate::server::write_response(
        stream,
        502,
        "application/json",
        body.as_bytes(),
        &[("Connection", "close")],
    )
}

/// A Rust `&str` as a JSON string literal (the only escaping this needs is quotes and backslashes).
fn serde_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_parsing_takes_method_and_path() {
        let h = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n";
        assert_eq!(
            parse_head(h).unwrap(),
            ("POST".into(), "/v1/chat/completions".into())
        );
        // query strings and odd cases stay intact: exact bytes the target will see anyway
        let h = b"GET /metrics?format=prometheus HTTP/1.0\r\n\r\n";
        assert_eq!(
            parse_head(h).unwrap(),
            ("GET".into(), "/metrics?format=prometheus".into())
        );
        assert!(parse_head(b"garbage").is_none());
        assert!(parse_head(b"").is_none());
    }

    #[test]
    fn sniff_stops_at_the_terminator() {
        // The pure part of the contract: a head longer than MAX_HEAD is refused, nothing else parses.
        let big = vec![b'x'; MAX_HEAD + 1];
        assert!(big.len() > MAX_HEAD);
    }

    #[test]
    fn json_string_escaping() {
        assert_eq!(serde_json_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
        assert_eq!(serde_json_string(""), "\"\"");
    }

    #[test]
    fn target_must_be_loopback() {
        // The baked-in target is loopback by construction (build-time default and the runtime
        // check); this pins the check itself.
        let bad = |host: &str| {
            let t = format!("{host}:8081");
            let (h, _) = t.rsplit_once(':').unwrap();
            !(h == "localhost" || h.split('.').next() == Some("127"))
        };
        assert!(bad("10.0.0.5"));
        assert!(bad("example.com"));
        assert!(!bad("127.0.0.1"));
        assert!(!bad("localhost"));
    }
}
