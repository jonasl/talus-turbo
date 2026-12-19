//! Shared session-file container format (`STRSESS\x01`) and unified wire contract
//! (`SAVED` / `RESTORED` / `SERR <kind> <published> <message>`).
//!
//! Unifies the error taxonomy, checksummed header/trailer framing, atomic temp-file publish,
//! and protocol formatting across `qwen4exp`, `nemochonk` (replacing `NCHK0001` / `ERR SAVE:`),
//! and `gemma4`.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;

/// Magic header shared with `src/core/conversation_file.cpp` and `qwen4exp/conv_state/file.rs`.
pub const SESSION_MAGIC: [u8; 8] = *b"STRSESS\x01";
/// Trailer magic closing a complete session file.
pub const SESSION_END: [u8; 8] = *b"STRSEND\x01";
/// Container format version.
pub const SESSION_VERSION: u32 = 1;
/// Fixed header size in bytes.
pub const SESSION_HEADER_BYTES: usize = 64;
/// Fixed trailer size in bytes (`payload_hash:u64` + `SESSION_END`).
pub const SESSION_TRAILER_BYTES: usize = 16;

/// Why a `SAVE` / `RESTORE` operation failed (wire-compatible with `talus-server` & `qwen4exp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SessionError {
    #[default]
    None,
    Invalid,
    Storage,
    Memory,
    Io,
}

impl SessionError {
    /// Canonical lowercase wire token (`none`, `invalid`, `storage`, `memory`, `io`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Invalid => "invalid",
            Self::Storage => "storage",
            Self::Memory => "memory",
            Self::Io => "io",
        }
    }

    /// Maps an `io::Error` raw errno to the corresponding [`SessionError`] class.
    pub fn from_io_error(err: &io::Error) -> Self {
        match err.raw_os_error() {
            Some(28 | 122 | 27) => Self::Storage, // ENOSPC, EDQUOT, EFBIG
            Some(12) => Self::Memory,             // ENOMEM
            _ => Self::Io,
        }
    }
}

/// Outcome metadata attached to a session file operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionStatus {
    pub error: SessionError,
    pub published: bool,
    pub dir_flush_unsupported: bool,
}

/// Formats a `SAVED` protocol line.
pub fn format_saved_line(tokens: usize, bytes: u64, ms: f64) -> String {
    format!("SAVED {tokens} {bytes} {ms:.1}")
}

/// Formats a `RESTORED` protocol line.
pub fn format_restored_line(tokens: usize, bytes: u64, ms: f64) -> String {
    format!("RESTORED {tokens} {bytes} {ms:.1}")
}

/// Formats a single-line `SERR <kind> <published> <message>` error line.
pub fn format_serr_line(kind: SessionError, published: bool, why: &str) -> String {
    let one_line: String = why
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    format!("SERR {} {} {one_line}", kind.name(), u8::from(published))
}

/// Streaming FNV-1a 64-bit hash (matches `qwen4exp/conv_state/file.rs` and `conversation_file.cpp`).
#[derive(Clone, Copy, Debug)]
pub struct Fnv64(u64);

impl Default for Fnv64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv64 {
    pub const OFFSET: u64 = 14_695_981_039_346_656_037;
    pub const PRIME: u64 = 1_099_511_628_211;

    #[inline]
    pub const fn new() -> Self {
        Self(Self::OFFSET)
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(Self::PRIME);
        }
        self.0 = h;
    }

    #[inline]
    pub const fn finish(self) -> u64 {
        self.0
    }
}

/// One-shot FNV-1a 64-bit hash over `bytes`.
#[inline]
pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = Fnv64::new();
    h.update(bytes);
    h.finish()
}

/// Fixed 64-byte `STRSESS\x01` header shared by every engine using the unified session container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionHeader {
    pub model_fp: u64,
    pub config_fp: u64,
    pub payload_bytes: u64,
}

impl SessionHeader {
    /// Encodes the 64-byte little-endian header with trailing FNV-1a header hash.
    pub fn encode(&self) -> [u8; SESSION_HEADER_BYTES] {
        let mut buf = [0u8; SESSION_HEADER_BYTES];
        buf[0..8].copy_from_slice(&SESSION_MAGIC);
        buf[8..12].copy_from_slice(&SESSION_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&(SESSION_HEADER_BYTES as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&self.model_fp.to_le_bytes());
        buf[24..32].copy_from_slice(&self.config_fp.to_le_bytes());
        buf[32..40].copy_from_slice(&self.payload_bytes.to_le_bytes());
        // [40..56] reserved zeroes
        let hh = fnv64(&buf[0..56]);
        buf[56..64].copy_from_slice(&hh.to_le_bytes());
        buf
    }

    /// Decodes and validates a 64-byte header.
    pub fn decode(buf: &[u8; SESSION_HEADER_BYTES]) -> Result<Self, (SessionError, String)> {
        if buf[0..8] != SESSION_MAGIC {
            return Err((
                SessionError::Invalid,
                "invalid session magic (expected STRSESS\\x01)".to_string(),
            ));
        }
        let ver = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let hsz = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if ver != SESSION_VERSION || hsz as usize != SESSION_HEADER_BYTES {
            return Err((
                SessionError::Invalid,
                format!("unsupported session header version={ver} size={hsz}"),
            ));
        }
        let expected = u64::from_le_bytes(buf[56..64].try_into().unwrap());
        if fnv64(&buf[0..56]) != expected {
            return Err((
                SessionError::Invalid,
                "session header checksum mismatch".to_string(),
            ));
        }
        Ok(Self {
            model_fp: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            config_fp: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            payload_bytes: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        })
    }
}

/// Atomically writes a checksummed `STRSESS\x01` container (`header + payload + hash + STRSEND\x01`).
///
/// Writes to a sibling temporary file, fsyncs it, and renames over `path` so a crash or disk-full
/// error never leaves a truncated session file behind.
pub fn write_session_container(
    path: &Path,
    model_fp: u64,
    config_fp: u64,
    payload: &[u8],
) -> Result<(u64, SessionStatus), (SessionStatus, String)> {
    let tmp_path = path.with_file_name(format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("session"),
        std::process::id()
    ));
    let header = SessionHeader {
        model_fp,
        config_fp,
        payload_bytes: payload.len() as u64,
    };
    let h_bytes = header.encode();
    let p_hash = fnv64(payload);
    let mut trailer = [0u8; SESSION_TRAILER_BYTES];
    trailer[0..8].copy_from_slice(&p_hash.to_le_bytes());
    trailer[8..16].copy_from_slice(&SESSION_END);

    let write_res = (|| -> io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        f.write_all(&h_bytes)?;
        f.write_all(payload)?;
        f.write_all(&trailer)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        let st = SessionStatus {
            error: SessionError::from_io_error(&e),
            published: false,
            dir_flush_unsupported: false,
        };
        return Err((st, format!("write {}: {e}", tmp_path.display())));
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        let st = SessionStatus {
            error: SessionError::from_io_error(&e),
            published: false,
            dir_flush_unsupported: false,
        };
        return Err((st, format!("rename {}: {e}", path.display())));
    }
    let total = (SESSION_HEADER_BYTES + payload.len() + SESSION_TRAILER_BYTES) as u64;
    Ok((
        total,
        SessionStatus {
            error: SessionError::None,
            published: true,
            dir_flush_unsupported: false,
        },
    ))
}

/// Reads and verifies a `STRSESS\x01` container, checking header/payload checksums and model/config
/// fingerprints (`expected_model_fp`, `expected_config_fp`).
pub fn read_session_container(
    path: &Path,
    expected_model_fp: u64,
    expected_config_fp: u64,
) -> Result<(Vec<u8>, u64), (SessionError, String)> {
    let mut f = File::open(path).map_err(|e| {
        (
            SessionError::from_io_error(&e),
            format!("open {}: {e}", path.display()),
        )
    })?;
    let mut h_buf = [0u8; SESSION_HEADER_BYTES];
    f.read_exact(&mut h_buf).map_err(|e| {
        (
            SessionError::Invalid,
            format!("short header {}: {e}", path.display()),
        )
    })?;
    let hdr = SessionHeader::decode(&h_buf)?;
    if hdr.model_fp != expected_model_fp {
        return Err((
            SessionError::Invalid,
            format!(
                "model fingerprint mismatch (file {:016x}, engine {:016x})",
                hdr.model_fp, expected_model_fp
            ),
        ));
    }
    if hdr.config_fp != expected_config_fp {
        return Err((
            SessionError::Invalid,
            format!(
                "config fingerprint mismatch (file {:016x}, engine {:016x})",
                hdr.config_fp, expected_config_fp
            ),
        ));
    }
    let plen = usize::try_from(hdr.payload_bytes).map_err(|_| {
        (
            SessionError::Invalid,
            "session payload length overflow".to_string(),
        )
    })?;
    let mut payload = vec![0u8; plen];
    f.read_exact(&mut payload).map_err(|e| {
        (
            SessionError::Invalid,
            format!("truncated payload {}: {e}", path.display()),
        )
    })?;
    let mut trailer = [0u8; SESSION_TRAILER_BYTES];
    f.read_exact(&mut trailer).map_err(|e| {
        (
            SessionError::Invalid,
            format!("truncated trailer {}: {e}", path.display()),
        )
    })?;
    if trailer[8..16] != SESSION_END {
        return Err((
            SessionError::Invalid,
            "invalid session end magic".to_string(),
        ));
    }
    let expected_hash = u64::from_le_bytes(trailer[0..8].try_into().unwrap());
    if fnv64(&payload) != expected_hash {
        return Err((
            SessionError::Invalid,
            "session payload checksum mismatch".to_string(),
        ));
    }
    let total = (SESSION_HEADER_BYTES + plen + SESSION_TRAILER_BYTES) as u64;
    Ok((payload, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Instant;

    fn scratch_path(name: &str) -> PathBuf {
        let dir = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/test-scratch/talus-state-session-file"
        ));
        let _ = fs::create_dir_all(&dir);
        dir.join(format!("{name}-{}", std::process::id()))
    }

    #[test]
    fn roundtrip_and_corruption_detection() {
        let p = scratch_path("roundtrip.sess");
        let payload = b"hello unified session state";
        let (written, st) = write_session_container(&p, 0x1234, 0x5678, payload).unwrap();
        assert!(st.published);
        assert_eq!(
            written,
            (SESSION_HEADER_BYTES + payload.len() + SESSION_TRAILER_BYTES) as u64
        );

        let (read_back, total) = read_session_container(&p, 0x1234, 0x5678).unwrap();
        assert_eq!(read_back, payload);
        assert_eq!(total, written);

        // Model fingerprint mismatch rejected.
        assert_eq!(
            read_session_container(&p, 0x9999, 0x5678).unwrap_err().0,
            SessionError::Invalid
        );

        // Single bit flip in payload caught by FNV-1a checksum.
        let mut raw = fs::read(&p).unwrap();
        raw[SESSION_HEADER_BYTES + 2] ^= 1;
        fs::write(&p, &raw).unwrap();
        assert_eq!(
            read_session_container(&p, 0x1234, 0x5678).unwrap_err().0,
            SessionError::Invalid
        );

        let _ = fs::remove_file(&p);
    }

    #[test]
    fn wire_line_formatters() {
        assert_eq!(format_saved_line(128, 4096, 12.34), "SAVED 128 4096 12.3");
        assert_eq!(
            format_restored_line(128, 4096, 4.5),
            "RESTORED 128 4096 4.5"
        );
        assert_eq!(
            format_serr_line(SessionError::Storage, false, "disk\nfull\r\nhere"),
            "SERR storage 0 disk full  here"
        );
    }

    #[test]
    fn bench_session_container_write_read() {
        let p = scratch_path("bench.sess");
        let payload = vec![0xA5u8; 4 * 1024 * 1024]; // 4 MiB representative snapshot
        let t0 = Instant::now();
        let (written, _) = write_session_container(&p, 1, 2, &payload).unwrap();
        let tw = t0.elapsed();
        let t1 = Instant::now();
        let (back, _) = read_session_container(&p, 1, 2).unwrap();
        let tr = t1.elapsed();
        assert_eq!(back.len(), payload.len());
        let _ = fs::remove_file(&p);
        let mib = written as f64 / (1024.0 * 1024.0);
        eprintln!(
            "microbench session_file (4 MiB): write {:.2} ms ({:.0} MiB/s), read {:.2} ms ({:.0} MiB/s)",
            tw.as_secs_f64() * 1000.0,
            mib / tw.as_secs_f64().max(1e-9),
            tr.as_secs_f64() * 1000.0,
            mib / tr.as_secs_f64().max(1e-9)
        );
    }
}
