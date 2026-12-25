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

/// Emits a `BADM <slot> <cont>` batch-admission handoff line (`cont = 1` when the slot continues
/// into `BT`/`BDONE` decode, `cont = 0` when the leg closed on the control lines) and flushes.
pub fn write_badm_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    cont: bool,
) -> std::io::Result<()> {
    writeln!(out, "BADM {slot} {}", usize::from(cont))?;
    out.flush()
}

/// Emits a `BPP <slot> <done> <total> <ms> <tps>` prefill progress line (drives TUI live prefill
/// rate and ETA) and flushes `out`.
pub fn write_bpp_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    done: usize,
    total: usize,
    elapsed_ms: f64,
) -> std::io::Result<()> {
    let tps = if elapsed_ms > 0.0 {
        (done as f64) * 1000.0 / elapsed_ms
    } else {
        0.0
    };
    writeln!(out, "BPP {slot} {done} {total} {elapsed_ms:.1} {tps:.1}")?;
    out.flush()
}

/// Emits a `BRESUME <slot> <reused_tokens>` prefix-reuse notice and flushes `out`.
pub fn write_bresume_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    reused: usize,
) -> std::io::Result<()> {
    writeln!(out, "BRESUME {slot} {reused}")?;
    out.flush()
}

/// Emits a `BPDONE <slot> <prompt_tokens> <prefill_ms>` completion line for `BPREFILL` and flushes.
pub fn write_bpdone_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    prompt_tokens: usize,
    prefill_ms: f64,
) -> std::io::Result<()> {
    writeln!(out, "BPDONE {slot} {prompt_tokens} {prefill_ms:.1}")?;
    out.flush()
}

/// Emits a `BT <slot> <tok>` generated token line (drives TUI live decode rate) and flushes `out`.
pub fn write_bt_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    tok: i32,
) -> std::io::Result<()> {
    writeln!(out, "BT {slot} {tok}")?;
    out.flush()
}

/// Emits a `BDONE <slot> <gen_tokens> <reason> <gen_ms>` completion line and flushes `out`.
pub fn write_bdone_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    gen_tokens: usize,
    reason: &str,
    gen_ms: f64,
) -> std::io::Result<()> {
    writeln!(out, "BDONE {slot} {gen_tokens} {reason} {gen_ms:.1}")?;
    out.flush()
}

/// Emits a `BEVICT <slot>` idle-eviction notification and flushes `out`.
pub fn write_bevict_line(out: &mut (impl Write + ?Sized), slot: usize) -> std::io::Result<()> {
    writeln!(out, "BEVICT {slot}")?;
    out.flush()
}

/// Emits a `BERR <slot> <message>` (or `ERR <message>` when `is_batch == false`) and flushes `out`.
pub fn write_slot_err_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    is_batch: bool,
    msg: &str,
) -> std::io::Result<()> {
    if is_batch {
        writeln!(out, "BERR {slot} {msg}")?;
    } else {
        writeln!(out, "ERR {msg}")?;
    }
    out.flush()
}

/// Emits the `EVICTED` / `EVICT_BUSY` reply to an `EVICT` command and flushes `out`.
pub fn write_evict_reply(out: &mut (impl Write + ?Sized), busy: bool) -> std::io::Result<()> {
    if busy {
        writeln!(out, "EVICT_BUSY")?;
    } else {
        writeln!(out, "EVICTED")?;
    }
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

    #[test]
    fn formats_batch_wire_events() {
        let mut buf = Vec::new();
        write_bresume_line(&mut buf, 1, 512).unwrap();
        write_bpp_line(&mut buf, 1, 1024, 2048, 500.0).unwrap();
        write_bpdone_line(&mut buf, 1, 2048, 1000.0).unwrap();
        write_bt_line(&mut buf, 1, 42).unwrap();
        write_bdone_line(&mut buf, 1, 16, "stop", 250.5).unwrap();
        write_bevict_line(&mut buf, 1).unwrap();
        write_slot_err_line(&mut buf, 1, true, "oops").unwrap();
        write_slot_err_line(&mut buf, 0, false, "solo oops").unwrap();
        write_evict_reply(&mut buf, false).unwrap();
        write_evict_reply(&mut buf, true).unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "BRESUME 1 512\n\
             BPP 1 1024 2048 500.0 2048.0\n\
             BPDONE 1 2048 1000.0\n\
             BT 1 42\n\
             BDONE 1 16 stop 250.5\n\
             BEVICT 1\n\
             BERR 1 oops\n\
             ERR solo oops\n\
             EVICTED\n\
             EVICT_BUSY\n"
        );
    }
}
