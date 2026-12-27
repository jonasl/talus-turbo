//! Shared MoE expert-cache profile reader (`STRP` v1) and physical eviction report types
//! used by [`crate::sparse_expert_cache::SparseVmmExpertCache`].

use std::fs::File;
use std::io::Read;

/// Reads a `STRP` v1 hotness profile (`magic "STRP"`, `version n_layers n_expert slots n_ranked`
/// u32 header followed by `n_ranked` `(layer, expert)` u16 pairs ranked hottest first).
/// Returns `(ranked, slots)`.
pub fn read_expert_profile(
    path: &str,
    n_layers: i64,
    n_expert: i64,
) -> Result<(Vec<(i32, i32)>, i64), String> {
    let mut f = File::open(path).map_err(|_| format!("read_expert_profile: cannot open {path}"))?;
    let mut head = [0u8; 24];
    if f.read_exact(&mut head).is_err() {
        return Err(format!(
            "read_expert_profile: {path} is too short to hold a header"
        ));
    }
    if &head[0..4] != b"STRP" {
        return Err(format!(
            "read_expert_profile: {path} does not start with STRP"
        ));
    }
    let u = |i: usize| {
        u32::from_le_bytes([
            head[4 + i * 4],
            head[5 + i * 4],
            head[6 + i * 4],
            head[7 + i * 4],
        ])
    };
    let (version, nl, ne, want, n_ranked) = (u(0), u(1), u(2), u(3), u(4));
    if version != 1 {
        return Err(format!(
            "read_expert_profile: {path} is a version {version} profile but this engine reads version 1"
        ));
    }
    if nl as i64 != n_layers || ne as i64 != n_expert {
        return Err(format!(
            "read_expert_profile: {path} is {nl}x{ne} but this model is {n_layers}x{n_expert}"
        ));
    }
    if n_ranked > want {
        return Err("read_expert_profile: the header claims more ranked pairs than slots".into());
    }
    let mut raw = vec![0u8; n_ranked as usize * 4];
    if n_ranked > 0 && f.read_exact(&mut raw).is_err() {
        return Err("read_expert_profile: the ranked list is truncated".into());
    }
    let mut ranked = Vec::with_capacity(n_ranked as usize);
    for i in 0..n_ranked as usize {
        let l = u16::from_le_bytes([raw[i * 4], raw[i * 4 + 1]]) as i32;
        let e = u16::from_le_bytes([raw[i * 4 + 2], raw[i * 4 + 3]]) as i32;
        if l as i64 >= n_layers || e as i64 >= n_expert {
            return Err(format!(
                "read_expert_profile: pair {i} is (layer {l}, expert {e}), out of range"
            ));
        }
        ranked.push((l, e));
    }
    Ok((ranked, want as i64))
}

/// Physical reclamation summary returned by [`crate::SparseVmmExpertCache::evict_coldest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictReport {
    /// Expert slots evicted back to unmapped state.
    pub slots: usize,
    /// Exact physical VMM bytes unmapped and returned to the OS.
    pub bytes: u64,
    /// Number of 2 MiB VMM granularity chunks physically released.
    pub chunks_unmapped: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_expert_profile_roundtrip_and_rejects_foreign_magic() {
        let dir =
            std::env::temp_dir().join(format!("talus_mem_expert_prof_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("prof.bin");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"STRP");
        for v in [1u32, 2, 4, 3, 2] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for (l, e) in [(0u16, 3u16), (1, 2)] {
            buf.extend_from_slice(&l.to_le_bytes());
            buf.extend_from_slice(&e.to_le_bytes());
        }
        std::fs::write(&p, &buf).unwrap();
        let (ranked, slots) = read_expert_profile(p.to_str().unwrap(), 2, 4).unwrap();
        assert_eq!(ranked, vec![(0, 3), (1, 2)]);
        assert_eq!(slots, 3);

        buf[0] = b'X';
        std::fs::write(&p, &buf).unwrap();
        assert!(read_expert_profile(p.to_str().unwrap(), 2, 4).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
