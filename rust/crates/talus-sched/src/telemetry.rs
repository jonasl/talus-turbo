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

/// Formats a `VROW <row_bytes> <row_cap> <entries> <hits> <tower_bytes> <floor_bytes>` line
/// without a trailing newline (for `ServeStartup::vrow` and `emit!` callers).
pub fn format_vrow_line(
    row_bytes: u64,
    row_cap: u64,
    entries: usize,
    hits: u64,
    tower_bytes: u64,
    floor_bytes: u64,
) -> String {
    format!("VROW {row_bytes} {row_cap} {entries} {hits} {tower_bytes} {floor_bytes}")
}

/// Emits a `VROW <row_bytes> <row_cap> <entries> <hits> <tower_bytes> <floor_bytes>` line and flushes `out`.
pub fn write_vrow_line(
    out: &mut (impl Write + ?Sized),
    row_bytes: u64,
    row_cap: u64,
    entries: usize,
    hits: u64,
    tower_bytes: u64,
    floor_bytes: u64,
) -> std::io::Result<()> {
    writeln!(
        out,
        "{}",
        format_vrow_line(row_bytes, row_cap, entries, hits, tower_bytes, floor_bytes)
    )?;
    out.flush()
}

/// Formats a `VMS <slot> <total_ms> <prep_ms>` line (vision middleware timing) without a trailing newline.
pub fn format_vms_line(slot: i32, total_ms: f64, prep_ms: f64) -> String {
    format!("VMS {slot} {total_ms:.1} {prep_ms:.1}")
}

/// Emits a `VMS <slot> <total_ms> <prep_ms>` line and flushes `out`.
pub fn write_vms_line(
    out: &mut (impl Write + ?Sized),
    slot: i32,
    total_ms: f64,
    prep_ms: f64,
) -> std::io::Result<()> {
    writeln!(out, "{}", format_vms_line(slot, total_ms, prep_ms))?;
    out.flush()
}

/// Emits the `SHRUNK <freed_bytes> <avail_bytes>` reply to a `SHRINK` command and flushes `out`.
pub fn write_shrunk_line(
    out: &mut (impl Write + ?Sized),
    freed_bytes: u64,
    avail_bytes: u64,
) -> std::io::Result<()> {
    writeln!(out, "SHRUNK {freed_bytes} {avail_bytes}")?;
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

    #[test]
    fn formats_vrow_vms_and_shrunk_lines() {
        assert_eq!(
            format_vrow_line(1024, 268435456, 42, 100, 1700000000, 0),
            "VROW 1024 268435456 42 100 1700000000 0"
        );
        assert_eq!(format_vms_line(3, 125.5, 45.2), "VMS 3 125.5 45.2");
        let mut buf = Vec::new();
        write_vrow_line(&mut buf, 1024, 268435456, 42, 100, 1700000000, 0).unwrap();
        write_vms_line(&mut buf, 3, 125.5, 45.2).unwrap();
        write_shrunk_line(&mut buf, 4096, 65536).unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "VROW 1024 268435456 42 100 1700000000 0\n\
             VMS 3 125.5 45.2\n\
             SHRUNK 4096 65536\n"
        );
    }
}
