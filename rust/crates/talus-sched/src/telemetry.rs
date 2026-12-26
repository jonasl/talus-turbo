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

/// Canonical terminal reason emitted on `DONE`, `BPDONE`, and `BDONE` lines.
///
/// Using this enum at engine call sites prevents non-canonical strings (such as `"eos"` instead
/// of `"stop"`, or `"stop"` on a cancellation) from drifting across engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancel,
    Error,
    NonFinite,
}

impl FinishReason {
    /// Returns the canonical lowercase wire token for this reason.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancel => "cancel",
            Self::Error => "error",
            Self::NonFinite => "nonfinite",
        }
    }
}

impl std::fmt::Display for FinishReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The completion census for a `BPREFILL` admission.
///
/// `prompt_tokens` is the complete prompt length, while `reuse` and `fresh` describe how that
/// prompt was divided between the restored prefix and tokens computed by this engine.  Keeping the
/// census explicit prevents a cache hit from being mistaken for freshly computed prefill work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchPrefillDoneStats {
    pub prompt_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish: FinishReason,
    pub reuse: usize,
    pub fresh: usize,
}

/// Optional speculative-draft counters appended to a slot's `BDONE` line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchDraftStats {
    pub accepted: usize,
    pub offered: usize,
}

/// Emits a `BPP <slot> <done> <total> <ms> <tps>` prefill progress line (drives TUI live prefill
/// rate and ETA) and flushes `out`.
///
/// `done` is cumulative and includes `reuse`; the reported rate is computed from only the fresh
/// tokens, `done - reuse`, over the compute window.  This is the BPREFILL counterpart of the solo
/// `PP` line, whose server-side progress accounting adds the resume count itself.
pub fn write_bpp_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    done: usize,
    total: usize,
    elapsed_ms: f64,
    reuse: usize,
) -> std::io::Result<()> {
    let fresh = done.saturating_sub(reuse);
    let tps = if elapsed_ms > 0.0 {
        (fresh as f64) * 1000.0 / elapsed_ms
    } else {
        0.0
    };
    writeln!(out, "BPP {slot} {done} {total} {elapsed_ms:.1} {tps:.1}")?;
    out.flush()
}

/// Emits a `BPRESUME <slot> <reused_tokens>` prefix-reuse notice and flushes `out`.
pub fn write_bpresume_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    reused: usize,
) -> std::io::Result<()> {
    writeln!(out, "BPRESUME {slot} {reused}")?;
    out.flush()
}

/// Emits the full `BPDONE <slot> <pf_n> <pf_ms> <dec_ms> <finish> <resume> <fresh>` line for a
/// `BPREFILL` admission and flushes `out`.
pub fn write_bpdone_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    stats: &BatchPrefillDoneStats,
) -> std::io::Result<()> {
    writeln!(
        out,
        "BPDONE {} {} {:.1} {:.1} {} {} {}",
        slot,
        stats.prompt_tokens,
        stats.prefill_ms,
        stats.decode_ms,
        stats.finish.as_str(),
        stats.reuse,
        stats.fresh
    )?;
    out.flush()
}

/// Emits the first-token `BPT <slot> <tok>` line of a `BPREFILL` admission and flushes `out`.
pub fn write_bpt_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    tok: i32,
) -> std::io::Result<()> {
    writeln!(out, "BPT {slot} {tok}")?;
    out.flush()
}

/// Emits `BPADMIT <slot> <cont>` and flushes `out`.  `cont` tells the server whether the slot
/// continues decoding after the admission handshake.
pub fn write_bpadmit_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    cont: bool,
) -> std::io::Result<()> {
    writeln!(out, "BPADMIT {slot} {}", usize::from(cont))?;
    out.flush()
}

/// Emits a `BPERR <slot> <message>` BPREFILL failure and flushes `out`.
pub fn write_bp_err_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    msg: &str,
) -> std::io::Result<()> {
    writeln!(out, "BPERR {slot} {msg}")?;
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

/// Emits a `BDONE <slot> <gen_tokens> <reason> <gen_ms> [<draft_accepted> <draft_offered>]`
/// completion line and flushes `out`.  Draft counters are omitted entirely when `draft` is `None`;
/// when present, both fields are emitted so the server can distinguish them from older engines.
pub fn write_bdone_line(
    out: &mut (impl Write + ?Sized),
    slot: usize,
    gen_tokens: usize,
    reason: FinishReason,
    gen_ms: f64,
    draft: Option<BatchDraftStats>,
) -> std::io::Result<()> {
    write!(
        out,
        "BDONE {slot} {gen_tokens} {} {gen_ms:.1}",
        reason.as_str()
    )?;
    if let Some(draft) = draft {
        write!(out, " {} {}", draft.accepted, draft.offered)?;
    }
    writeln!(out)?;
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
        write_bpresume_line(&mut buf, 1, 512).unwrap();
        // Only 512 of the 1024 cumulative tokens are fresh; the golden rate is therefore 1024,
        // not the 2048 tokens/s produced by dividing the cumulative count.
        write_bpp_line(&mut buf, 1, 1024, 2048, 500.0, 512).unwrap();
        write_bpdone_line(
            &mut buf,
            1,
            &BatchPrefillDoneStats {
                prompt_tokens: 2048,
                prefill_ms: 1000.0,
                decode_ms: 2.5,
                finish: FinishReason::Length,
                reuse: 512,
                fresh: 1536,
            },
        )
        .unwrap();
        write_bpt_line(&mut buf, 1, 42).unwrap();
        write_bpadmit_line(&mut buf, 1, true).unwrap();
        write_bt_line(&mut buf, 1, 42).unwrap();
        write_bdone_line(
            &mut buf,
            1,
            16,
            FinishReason::Stop,
            250.5,
            Some(BatchDraftStats {
                accepted: 3,
                offered: 5,
            }),
        )
        .unwrap();
        write_bdone_line(&mut buf, 2, 4, FinishReason::Length, 10.0, None).unwrap();
        write_bp_err_line(&mut buf, 3, "prefill failed").unwrap();
        write_bevict_line(&mut buf, 1).unwrap();
        write_slot_err_line(&mut buf, 1, true, "oops").unwrap();
        write_slot_err_line(&mut buf, 0, false, "solo oops").unwrap();
        write_evict_reply(&mut buf, false).unwrap();
        write_evict_reply(&mut buf, true).unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "BPRESUME 1 512\n\
             BPP 1 1024 2048 500.0 1024.0\n\
             BPDONE 1 2048 1000.0 2.5 length 512 1536\n\
             BPT 1 42\n\
             BPADMIT 1 1\n\
             BT 1 42\n\
             BDONE 1 16 stop 250.5 3 5\n\
             BDONE 2 4 length 10.0\n\
             BPERR 3 prefill failed\n\
             BEVICT 1\n\
             BERR 1 oops\n\
             ERR solo oops\n\
             EVICTED\n\
             EVICT_BUSY\n"
        );
    }

    #[test]
    fn finish_reason_canonical_strings() {
        assert_eq!(FinishReason::Stop.as_str(), "stop");
        assert_eq!(FinishReason::Length.as_str(), "length");
        assert_eq!(FinishReason::Cancel.as_str(), "cancel");
        assert_eq!(FinishReason::Error.as_str(), "error");
        assert_eq!(FinishReason::NonFinite.as_str(), "nonfinite");
        assert_eq!(format!("{}", FinishReason::Stop), "stop");
    }

    #[test]
    fn wire_conformance_bprefill_and_bgen_sequences() {
        // Cold BPREFILL -> continue decode -> natural stop with draft stats
        let mut cold = Vec::new();
        write_bpresume_line(&mut cold, 0, 0).unwrap();
        write_bpp_line(&mut cold, 0, 1024, 1024, 250.0, 0).unwrap();
        write_bpt_line(&mut cold, 0, 99).unwrap();
        write_bpdone_line(
            &mut cold,
            0,
            &BatchPrefillDoneStats {
                prompt_tokens: 1024,
                prefill_ms: 250.0,
                decode_ms: 0.0,
                finish: FinishReason::Length,
                reuse: 0,
                fresh: 1024,
            },
        )
        .unwrap();
        write_bpadmit_line(&mut cold, 0, true).unwrap();
        write_bt_line(&mut cold, 0, 100).unwrap();
        write_bdone_line(
            &mut cold,
            0,
            2,
            FinishReason::Stop,
            15.2,
            Some(BatchDraftStats {
                accepted: 1,
                offered: 2,
            }),
        )
        .unwrap();
        let cold_s = String::from_utf8(cold).unwrap();
        let cold_lines: Vec<&str> = cold_s.lines().collect();
        assert_eq!(
            cold_lines,
            vec![
                "BPRESUME 0 0",
                "BPP 0 1024 1024 250.0 4096.0",
                "BPT 0 99",
                "BPDONE 0 1024 250.0 0.0 length 0 1024",
                "BPADMIT 0 1",
                "BT 0 100",
                "BDONE 0 2 stop 15.2 1 2",
            ]
        );
        // Every BPDONE must carry all 8 whitespace-separated tokens (verb + 7 fields).
        assert_eq!(cold_lines[3].split_whitespace().count(), 8);

        // Warm BPREFILL cancelled mid-prefill: reuse-aware BPP TPS and 8-token cancel BPDONE.
        let mut cancel = Vec::new();
        write_bpresume_line(&mut cancel, 2, 1000).unwrap();
        write_bpp_line(&mut cancel, 2, 1000, 3000, 0.0, 1000).unwrap();
        write_bpp_line(&mut cancel, 2, 1500, 3000, 250.0, 1000).unwrap();
        write_bpdone_line(
            &mut cancel,
            2,
            &BatchPrefillDoneStats {
                prompt_tokens: 3000,
                prefill_ms: 250.0,
                decode_ms: 0.0,
                finish: FinishReason::Cancel,
                reuse: 1000,
                fresh: 2000,
            },
        )
        .unwrap();
        write_bpadmit_line(&mut cancel, 2, false).unwrap();
        assert_eq!(
            String::from_utf8(cancel).unwrap(),
            "BPRESUME 2 1000\n\
             BPP 2 1000 3000 0.0 0.0\n\
             BPP 2 1500 3000 250.0 2000.0\n\
             BPDONE 2 3000 250.0 0.0 cancel 1000 2000\n\
             BPADMIT 2 0\n"
        );

        // Control-line BGEN admission: RESUME + PP (fresh_read, total_prompt) + T + DONE + BADM.
        let mut bgen = Vec::new();
        crate::write_resume_line(&mut bgen, 512).unwrap();
        crate::write_pp_line(&mut bgen, 512, 1024, 100.0).unwrap();
        crate::write_token_line(&mut bgen, 7).unwrap();
        crate::write_done_line(
            &mut bgen,
            &crate::DoneStats {
                produced: 1,
                prompt_tokens: 1024,
                prompt_ms: 100.0,
                decode_ms: 0.0,
                finish: FinishReason::Length.as_str(),
                accepted: 0,
                offered: 0,
                reuse: 512,
                fresh: 512,
            },
        )
        .unwrap();
        write_badm_line(&mut bgen, 1, true).unwrap();
        let bgen_s = String::from_utf8(bgen).unwrap();
        let bgen_lines: Vec<&str> = bgen_s.lines().collect();
        assert_eq!(
            bgen_lines,
            vec![
                "RESUME 512",
                "PP 512 1024 100 5120.0",
                "T 7",
                "DONE 1 1024 100.0 0.0 length 0 0 512 0 0 0 0 0.0 512 0",
                "BADM 1 1",
            ]
        );
        // Full DONE carries 16 whitespace-separated tokens (verb + 15 fields).
        assert_eq!(bgen_lines[3].split_whitespace().count(), 16);
    }
}
