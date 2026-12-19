//! Shared `MEM` and `POOL` telemetry formatting for the stdio engine protocol.

use std::io::Write;

/// Formats a per-slot cell usage vector into the wire format (`"-"` when empty, else CSV).
pub fn format_pool_slots(slots: &[u64]) -> String {
    if slots.is_empty() {
        "-".to_string()
    } else {
        slots
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// Formats and flushes a `POOL <cells> <free> <main> <slots_csv> mib=<kv_mib>` line.
pub fn write_pool_line(
    out: &mut (impl Write + ?Sized),
    cells: u64,
    free: u64,
    main: u64,
    slots: &[u64],
    kv_mib: u64,
) -> std::io::Result<()> {
    let slots_s = format_pool_slots(slots);
    writeln!(out, "POOL {cells} {free} {main} {slots_s} mib={kv_mib}")?;
    out.flush()
}

/// Emits a `MEM <kv pairs>` line and flushes `out`.
pub fn write_mem_line(
    out: &mut (impl Write + ?Sized),
    fields: &[(&str, u64)],
) -> std::io::Result<()> {
    write!(out, "MEM")?;
    for (k, v) in fields {
        write!(out, " {k}={v}")?;
    }
    writeln!(out)?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_mem_and_pool_lines() {
        let mut buf = Vec::new();
        write_mem_line(
            &mut buf,
            &[("weights", 1024), ("mtp", 0), ("conv_cache", 256)],
        )
        .unwrap();
        write_pool_line(&mut buf, 16384, 8192, 4096, &[1024, 2048], 512).unwrap();
        write_pool_line(&mut buf, 4096, 4096, 0, &[], 0).unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "MEM weights=1024 mtp=0 conv_cache=256\n\
             POOL 16384 8192 4096 1024,2048 mib=512\n\
             POOL 4096 4096 0 - mib=0\n"
        );
    }
}
