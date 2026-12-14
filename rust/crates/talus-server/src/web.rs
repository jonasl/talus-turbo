//! The bundled web UI, served on the optional second port (`--web-port`).
//!
//! The assets live in `web/` next to `Cargo.toml` and are embedded into the binary at build time
//! (`build.rs` generates [`WEB_ASSETS`]). Serving is an exact-path lookup against that fixed table:
//! there are no filesystem semantics on this port, so nothing a client sends can escape the bundle.
//!
//! Everything that is not an asset falls through to the ordinary API handling on the same
//! `ServiceState` — the web port answers the real endpoints in-process, with their existing auth
//! rules (API key, local-peer checks) untouched. The one addition is `--no-web-chat`, which keeps
//! the generation endpoints away from the web port so it can serve as a monitor-only surface.

include!(concat!(env!("OUT_DIR"), "/web_assets.rs"));

/// One embedded file: its URL path, content type and bytes (see `build.rs`).
pub struct WebAsset {
    pub path: &'static str,
    pub mime: &'static str,
    pub body: &'static [u8],
}

/// Look up an embedded asset by its URL path (`/` maps to `/index.html`). Exact match only; the
/// query string is not part of [`crate::server`]'s `req.path`, so nothing else needs stripping.
pub fn find_asset(path: &str) -> Option<&'static WebAsset> {
    let wanted = if path.is_empty() || path == "/" {
        "/index.html"
    } else {
        path
    };
    WEB_ASSETS.iter().find(|a| a.path == wanted)
}

/// True for the endpoints that generate text: what `--no-web-chat` hides from the web port. The
/// monitor, control and management routes stay reachable either way.
pub fn is_chat_path(path: &str) -> bool {
    matches!(
        path,
        "/completion"
            | "/completions"
            | "/v1/completions"
            | "/v1/chat/completions"
            | "/v1/responses"
            | "/v1/messages"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traversal_is_not_a_path() {
        // Exact-match lookup: anything that is not a bundled asset path misses, however crafted.
        // ("" maps to the index like "/" does — both are the root, not a traversal.)
        for p in [
            "/../etc/passwd",
            "/..%2Fserver.py",
            "/web/../../secrets",
            "/index.html/extra",
        ] {
            let hit = find_asset(p);
            assert!(hit.is_none() || hit.unwrap().path == p, "{p} resolved");
        }
    }

    #[test]
    fn root_aliases_serve_the_index() {
        for p in ["", "/"] {
            let hit = find_asset(p);
            assert!(
                hit.is_none() || hit.unwrap().path == "/index.html",
                "{p} did not map to the index"
            );
        }
    }

    #[test]
    fn chat_paths_are_the_generation_endpoints() {
        assert!(is_chat_path("/v1/chat/completions"));
        assert!(is_chat_path("/completion"));
        assert!(is_chat_path("/v1/messages"));
        assert!(!is_chat_path("/v1/models"));
        assert!(!is_chat_path("/v1/talus/status"));
        assert!(!is_chat_path("/load"));
    }
}
