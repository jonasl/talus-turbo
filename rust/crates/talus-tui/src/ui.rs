//! Drawing. One function per screen; `draw` picks the screen and overlays a dialog when one is open.

use crate::app::{App, Modal, Row, Screen};
use crate::stats::{fmt_tokens, fmt_uptime, summarize, SlotStatus, Snapshot};
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Cell, Clear, Gauge, Paragraph, Row as TRow, Table, Wrap};
use ratatui::Frame;
use talus_presets::{Bind, Group, Level, Quality, MODELS};

const ACCENT: Color = Color::Cyan;
const GOOD: Color = Color::Green;
const WARN: Color = Color::Yellow;
const BAD: Color = Color::Red;
const DIM: Color = Color::DarkGray;

/// Requests the speed summary averages over.
pub const SUMMARY_N: usize = 10;

pub fn draw(f: &mut Frame, app: &App, server_url: &str) {
    let [head, body, foot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(5),
        Constraint::Length(1),
    ])
    .areas(f.area());
    draw_header(f, head, app, server_url);
    match app.screen {
        Screen::Status => draw_status(f, body, app, server_url),
        Screen::Models => draw_models(f, body, app),
        Screen::Tuning => draw_tuning(f, body, app),
        Screen::Bench => draw_bench(f, body, app),
    }
    draw_footer(f, foot, app);
    match &app.modal {
        Modal::None => {}
        Modal::Confirm {
            title,
            lines,
            warning,
            ..
        } => {
            let mut text: Vec<Line> = lines.iter().map(|l| Line::from(l.as_str())).collect();
            if let Some(w) = warning {
                text.push(Line::from(""));
                text.push(Line::from(Span::styled(
                    format!("! {w}"),
                    Style::new().fg(WARN).bold(),
                )));
            }
            text.push(Line::from(""));
            text.push(Line::from(vec![
                Span::styled("[y]", Style::new().fg(GOOD).bold()),
                Span::raw(" apply   "),
                Span::styled("[n]", Style::new().fg(BAD).bold()),
                Span::raw(" cancel"),
            ]));
            dialog(f, title, text);
        }
        Modal::Message { title, lines } => {
            let mut text: Vec<Line> = lines.iter().map(|l| Line::from(l.as_str())).collect();
            text.push(Line::from(""));
            text.push(Line::from(Span::styled(
                "press any key",
                Style::new().fg(DIM),
            )));
            dialog(f, title, text);
        }
        Modal::ConfirmBench { lines, .. } => {
            let mut text: Vec<Line> = lines.iter().map(|l| Line::from(l.as_str())).collect();
            text.push(Line::from(""));
            text.push(Line::from(vec![
                Span::styled("[y]", Style::new().fg(GOOD).bold()),
                Span::raw(" start   "),
                Span::styled("[n]", Style::new().fg(BAD).bold()),
                Span::raw(" cancel"),
            ]));
            dialog(f, "Start a bench run?", text);
        }
        Modal::Help => dialog(f, "Keys", help_lines()),
    }
}

fn help_lines() -> Vec<Line<'static>> {
    [
        (
            "1 2 3 4 / Tab",
            "switch screen: Status, Models, Tuning, Bench",
        ),
        ("Up Down / j k", "move"),
        ("Enter", "Models: tune this model"),
        ("Left Right / h l", "Tuning: change the value"),
        ("d", "Tuning: this option back to our tuned default"),
        ("r", "Tuning: every option back to our tuned defaults"),
        ("a", "Tuning: apply (asks first; restarts the engine)"),
        (
            "s / l / c",
            "Bench: start a smoke run (asks first) / candidate level / cancel",
        ),
        ("g / F5", "refresh now"),
        ("q / Esc", "quit (the server keeps running)"),
    ]
    .into_iter()
    .map(|(k, v)| {
        Line::from(vec![
            Span::styled(format!("{k:<18}"), Style::new().fg(ACCENT).bold()),
            Span::raw(v),
        ])
    })
    .collect()
}

fn dialog(f: &mut Frame, title: &str, text: Vec<Line>) {
    let area = f.area();
    let max_inner = area.width.saturating_sub(6).clamp(20, 76);
    let inner = text
        .iter()
        .map(|l| l.width() as u16)
        .max()
        .unwrap_or(20)
        .clamp(30, max_inner);
    let width = (inner + 2).min(area.width);
    // lines longer than the box wrap
    let rows: u16 = text
        .iter()
        .map(|l| (l.width() as u16).div_ceil(inner).max(1))
        .sum();
    let height = (rows + 2).min(area.height);
    let r = Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    };
    f.render_widget(Clear, r);
    f.render_widget(
        Paragraph::new(text).wrap(Wrap { trim: false }).block(
            Block::bordered()
                .title(format!(" {title} "))
                .border_style(Style::new().fg(ACCENT)),
        ),
        r,
    );
}

fn draw_header(f: &mut Frame, area: Rect, app: &App, url: &str) {
    let mut spans = vec![
        Span::styled(" Talus ", Style::new().fg(Color::Black).bg(ACCENT).bold()),
        Span::raw(" "),
    ];
    for (i, s) in Screen::ALL.iter().enumerate() {
        let label = format!(" {} {} ", i + 1, s.title());
        if *s == app.screen {
            spans.push(Span::styled(
                label,
                Style::new().add_modifier(Modifier::REVERSED | Modifier::BOLD),
            ));
        } else {
            spans.push(Span::raw(label));
        }
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
    let conn = match (&app.last_error, &app.snapshot) {
        (None, Some(_)) => Span::styled(format!("● {url} "), Style::new().fg(GOOD)),
        (Some(_), _) if app.restart_model.is_some() => {
            Span::styled(format!("◌ restarting {url} "), Style::new().fg(WARN))
        }
        (Some(_), _) => Span::styled(format!("✗ no answer from {url} "), Style::new().fg(BAD)),
        (None, None) => Span::styled(format!("… {url} "), Style::new().fg(DIM)),
    };
    f.render_widget(
        Paragraph::new(Line::from(conn)).alignment(Alignment::Right),
        area,
    );
}

fn draw_footer(f: &mut Frame, area: Rect, app: &App) {
    let hints = match app.screen {
        Screen::Status => "1-4 screens · g refresh · ? keys · q quit (the server keeps running)",
        Screen::Models => "↑↓ move · Enter tune this model · ? keys · q quit",
        Screen::Tuning => "↑↓ move · ←→ change · d default · r reset all · a apply · ? keys",
        Screen::Bench => "s start smoke run · l candidate level · c cancel · ? keys · q quit",
    };
    let line = match &app.notice {
        Some(n) => Line::from(vec![
            Span::styled(format!(" {n} "), Style::new().fg(WARN).bold()),
            Span::styled(hints, Style::new().fg(DIM)),
        ]),
        None => Line::from(Span::styled(format!(" {hints}"), Style::new().fg(DIM))),
    };
    f.render_widget(Paragraph::new(line), area);
}

fn model_name(id: Option<&str>, fallback: &str) -> String {
    id.and_then(talus_presets::model)
        .map(|m| m.name.to_string())
        .unwrap_or_else(|| fallback.to_string())
}

fn level_text(s: &Snapshot) -> String {
    match &s.selection {
        Some(sel) => match Level::parse(&sel.level) {
            Some(Level::Balanced) => "Balanced (our tuned defaults)".into(),
            Some(l) => l.label().into(),
            None => "Custom".into(),
        },
        None => "Balanced (our tuned defaults)".into(),
    }
}

fn kv(k: &str, v: Vec<Span<'static>>) -> Line<'static> {
    let mut spans = vec![Span::styled(format!(" {k:<12} "), Style::new().fg(DIM))];
    spans.extend(v);
    Line::from(spans)
}

/// One Serving-pane line for the vision path: a row-cache utilisation gauge
/// in the KV row's geometry - the full bar run, carrying the whole reading on
/// its face.  The face leads with the moving ledger (bytes in use and the
/// percentage of capacity), then brackets hold the row cache's counters like
/// KV's slot breakdown, the tower's static reservation as one held/fenced
/// pair, and the server's picture cache last.  The gauge clamps its face to
/// the bar's run when the pane narrows and clips from the tail, so that order
/// is also the degradation order: the cache count goes first.
struct VisionRow {
    ratio: f64,
    label: String,
}

/// Draw the `Vision` gauge line in the KV row's geometry: label column, full
/// gauge run, pane edge.  Same allocation and same widget the KV row uses for
/// its `N of M ... [bracket]` reading, so both bars mean the same thing.
fn vision_gauge_row(f: &mut Frame, row: Rect, vr: &VisionRow) {
    let [lab, bar, edge_col] = Layout::horizontal([
        Constraint::Length(14),
        Constraint::Min(10),
        Constraint::Length(1),
    ])
    .areas(row);
    f.render_widget(
        Paragraph::new(Span::styled(" Vision", Style::new().fg(DIM))),
        lab,
    );
    f.render_widget(
        Gauge::default()
            .ratio(vr.ratio)
            .label(vr.label.clone())
            .gauge_style(Style::new().fg(ACCENT).bg(Color::Indexed(236))),
        bar,
    );
    f.render_widget(
        Paragraph::new(Span::styled("│", Style::new().fg(DIM))),
        edge_col,
    );
}

fn draw_status(f: &mut Frame, area: Rect, app: &App, url: &str) {
    let Some(s) = app.snapshot.as_ref() else {
        let mut lines = vec![
            Line::from(""),
            Line::from(format!("  Waiting for talus-server at {url} ...")),
            Line::from(""),
            Line::from("  Start the server first, for example:"),
            Line::from("    talus-server --control-dir /etc/talus"),
            Line::from("  or point the TUI elsewhere:  talus-tui --server http://HOST:PORT"),
        ];
        if let Some(e) = &app.last_error {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                format!("  {e}"),
                Style::new().fg(BAD),
            )));
        }
        f.render_widget(
            Paragraph::new(lines).block(Block::bordered().title(" Status ")),
            area,
        );
        return;
    };
    let kv_present = s.kv_pool.is_some();
    let top_height = if kv_present { 10 } else { 9 };
    let n_slots = s.slots.len();
    let slots_height = ((n_slots as u16) + 2).max(3);

    let [top, slots_area, bottom] = Layout::vertical([
        Constraint::Length(top_height),
        Constraint::Length(slots_height),
        Constraint::Min(4),
    ])
    .areas(area);

    let [serving_area, speed_area] =
        Layout::horizontal([Constraint::Percentage(58), Constraint::Percentage(42)]).areas(top);

    // Serving
    let is_busy = s.running > 0
        || s.state == "generating"
        || s.slots.iter().any(|slot| slot.status != SlotStatus::Idle);
    let (state_txt, state_col) = if is_busy {
        ("● busy", ACCENT)
    } else {
        match s.state.as_str() {
            "idle" => ("● idle", GOOD),
            "restarting" => ("◌ restarting: serving pauses", WARN),
            "unloaded" => ("○ unloaded", DIM),
            "crashed" => ("✕ engine crashed: restarting shortly", WARN),
            "engine_restarting" => ("◌ engine restarting after a crash", WARN),
            "down" => ("✕ engine down (crash loop)", BAD),
            other => (other, DIM),
        }
    };
    let spec = s.preset.as_deref().and_then(talus_presets::model);
    let mem = match (s.mem_avail_gib, s.mem_total_gib) {
        (Some(a), Some(t)) => {
            let floor = spec.map(|m| m.min_free_gib as f64).unwrap_or(8.0);
            let col = if a < floor {
                BAD
            } else if a < floor + 4.0 {
                WARN
            } else {
                GOOD
            };
            vec![
                Span::styled(format!("{a:.1} GiB free"), Style::new().fg(col)),
                Span::raw(format!(
                    " of {t:.0} GiB   (keep at least {floor:.0} GiB free)"
                )),
            ]
        }
        _ => vec![Span::styled("not reported", Style::new().fg(DIM))],
    };
    let key = if s.api_key {
        "API key required"
    } else {
        "no API key"
    };
    let accuracy = match &s.last_error {
        Some(e) => vec![
            Span::raw(level_text(s)),
            Span::styled(format!("   last change failed: {e}"), Style::new().fg(WARN)),
        ],
        None => vec![Span::raw(level_text(s))],
    };

    let sum = summarize(&s.recent, SUMMARY_N);
    let active_slots = s
        .slots
        .iter()
        .filter(|slot| slot.status != SlotStatus::Idle)
        .count();

    let (perf_prefill, perf_decode, perf_note) = if is_busy {
        // Aggregate over what is actually being measured right now: the sum of
        // the live rates of the slots doing the work. A slot still finding its
        // first timing is left out of the sum rather than filled with an
        // invented average; a fabricated 1,050 t/s per active slot once turned
        // a 1,384 t/s reality into a 5,010 headline.
        let prefilling = s
            .slots
            .iter()
            .any(|slot| slot.status == SlotStatus::Prefill);
        let p = if !prefilling {
            "idle".to_string()
        } else {
            let p_sum: f64 = s
                .slots
                .iter()
                .filter(|slot| slot.status == SlotStatus::Prefill)
                .filter_map(|slot| slot.prompt_tps)
                .sum();
            if p_sum > 0.0 {
                format!("{p_sum:.0} tok/s")
            } else {
                "-".to_string()
            }
        };

        let decoding = s
            .slots
            .iter()
            .any(|slot| slot.status == SlotStatus::Decoding);
        let d = if !decoding {
            "idle".to_string()
        } else {
            let d_sum: f64 = s
                .slots
                .iter()
                .filter(|slot| slot.status == SlotStatus::Decoding)
                .filter_map(|slot| slot.decode_tps)
                .sum();
            if d_sum > 0.0 {
                format!("{d_sum:.1} tok/s")
            } else {
                "-".to_string()
            }
        };
        let note = if active_slots > 0 {
            format!(
                "   ({active_slots} slot{} active)",
                if active_slots == 1 { "" } else { "s" }
            )
        } else {
            "   (in flight, no slot held)".to_string()
        };
        (p, d, note)
    } else {
        (
            "idle".to_string(),
            "idle".to_string(),
            "   (all slots idle)".to_string(),
        )
    };

    let perf_line = kv(
        "Performance",
        vec![
            Span::styled(format!("prefill {:<11}", perf_prefill), Style::new().bold()),
            Span::raw("   "),
            Span::styled(format!("decode {:<11}", perf_decode), Style::new().bold()),
            Span::styled(perf_note, Style::new().fg(DIM)),
        ],
    );

    let lines_top = vec![
        kv(
            "Model",
            vec![
                Span::styled(
                    model_name(s.preset.as_deref(), &s.model),
                    Style::new().bold(),
                ),
                Span::raw("   "),
                Span::styled(state_txt.to_string(), Style::new().fg(state_col)),
                Span::styled(
                    format!("   up {}", fmt_uptime(s.uptime_s)),
                    Style::new().fg(DIM),
                ),
            ],
        ),
        kv("Accuracy", accuracy),
        kv("Memory", mem),
    ];

    // The vision path's claim on unified memory, in the KV idiom: one gauge
    // over the one ledger that moves - the row cache's utilisation, filling
    // with picture traffic and draining on evictions - with the rest of the
    // reading on the bar's face after it, in brackets.  Counters first like
    // KV's slot breakdown, then the tower's static reservation as a
    // held/fenced pair, then the server's picture cache; the gauge clamps
    // tail-first, so that order is the degradation order.  A clause appears
    // only once its measurement exists.
    let vision_row = s.vision.as_ref().and_then(|vi| {
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
        let mut ratio: Option<f64> = None;
        let mut face = String::new();
        let mut bracket: Vec<String> = Vec::new();
        if let (Some(b), Some(cap)) = (vi.row_bytes, vi.row_cap) {
            let r = if cap > 0 {
                (b as f64 / cap as f64).min(1.0)
            } else {
                0.0
            };
            ratio = Some(r);
            face = format!(
                "{:.1} of {:.0} MiB rows ({:.1}%)",
                mib(b),
                mib(cap),
                r * 100.0
            );
            bracket.push(format!("{} kept", vi.row_entries.unwrap_or(0)));
            bracket.push(format!("{} hits", vi.row_hits.unwrap_or(0)));
        }
        if let (Some(t), Some(fence)) = (vi.tower_bytes, vi.floor_bytes) {
            if t > 0 {
                bracket.push(format!("tower {:.1}/{:.1}G", gib(t), gib(fence)));
            }
        }
        if let (Some(e), Some(cap)) = (vi.picture_entries, vi.picture_cap) {
            let disk = vi.picture_bytes.map(|b| format!(" {:.1}G", gib(b)));
            bracket.push(
                match vi.picture_store.as_deref().or(vi.encoder.as_deref()) {
                    Some("ram") | Some("native") => format!("grid {e}/{cap}"),
                    Some("files") | Some("subprocess") => match disk {
                        Some(g) => format!("sve {e}/{cap}{g}"),
                        None => format!("sve {e}/{cap}"),
                    },
                    _ => format!("cache {e}/{cap}"),
                },
            );
        }
        if let (Some(e), Some(cap)) = (vi.video_entries, vi.video_cap) {
            let vb = vi.video_bytes.map(|b| format!(" {:.1}M", mib(b)));
            bracket.push(match vb {
                Some(g) => format!("vid {e}/{cap}{g}"),
                None => format!("vid {e}/{cap}"),
            });
        }
        (!face.is_empty() || !bracket.is_empty()).then(|| VisionRow {
            ratio: ratio.unwrap_or(0.0),
            label: if bracket.is_empty() {
                face
            } else if face.is_empty() {
                format!("[{}]", bracket.join(" · "))
            } else {
                format!("{} [{}]", face, bracket.join(" · "))
            },
        })
    });

    let lines_bot = vec![
        kv(
            "Server",
            vec![Span::raw(format!(
                "{}:{} · {} · {}",
                s.host,
                s.port,
                Bind::from_host(&s.host).label(),
                key
            ))],
        ),
        perf_line,
        kv("Requests", requests_line(s)),
    ];
    let block = Block::bordered().title(" Serving ");
    let inner = block.inner(serving_area);
    f.render_widget(block, serving_area);

    if let Some(pool) = s.kv_pool.as_ref() {
        let [top_info, kv_row, bot_info] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Length(1),
            Constraint::Length(4),
        ])
        .areas(inner);

        f.render_widget(Paragraph::new(lines_top), top_info);

        let [cl, cg, ce] = Layout::horizontal([
            Constraint::Length(14),
            Constraint::Min(10),
            Constraint::Length(1),
        ])
        .areas(kv_row);
        f.render_widget(
            Paragraph::new(Span::styled(" KV", Style::new().fg(DIM))),
            cl,
        );

        let allocated = pool.cells.saturating_sub(pool.free);
        let ratio = if pool.cells > 0 {
            (allocated as f64 / pool.cells as f64).min(1.0)
        } else {
            0.0
        };
        // One clock for the bracket: the pool's own per-slot held cells come
        // from the same ledger `allocated` is read from, while the slot
        // endpoint's `ctx_in_use` is a claim with a prompt-count fallback -
        // two systems that legitimately disagree mid-prefill, which is why
        // the gauge stopped quoting it.
        let held = pool.held().map(|h| format!("slots: {}", fmt_tokens(h)));
        let main = (pool.main > 0).then(|| format!("main: {}", fmt_tokens(pool.main)));
        let bracket = match (held, main) {
            (Some(h), Some(m)) => format!(" [{h} · {m}]"),
            (Some(h), None) => format!(" [{h}]"),
            (None, Some(m)) => format!(" [{m}]"),
            (None, None) => String::new(),
        };
        let label = format!(
            "{} of {} KV entries allocated ({:.1}%){bracket}",
            fmt_tokens(allocated),
            fmt_tokens(pool.cells),
            ratio * 100.0
        );
        f.render_widget(
            Gauge::default()
                .ratio(ratio)
                .label(label)
                .gauge_style(Style::new().fg(ACCENT).bg(Color::Indexed(236))),
            cg,
        );
        f.render_widget(Paragraph::new(Span::styled("│", Style::new().fg(DIM))), ce);

        if let Some(vr) = vision_row.as_ref() {
            let [vis_row, bot_rest] =
                Layout::vertical([Constraint::Length(1), Constraint::Length(3)]).areas(bot_info);
            vision_gauge_row(f, vis_row, vr);
            f.render_widget(Paragraph::new(lines_bot), bot_rest);
        } else {
            f.render_widget(Paragraph::new(lines_bot), bot_info);
        }
    } else if let Some(vr) = vision_row.as_ref() {
        let [top_info, vis_row, bot_info] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Length(1),
            Constraint::Length(3),
        ])
        .areas(inner);
        f.render_widget(Paragraph::new(lines_top), top_info);
        vision_gauge_row(f, vis_row, vr);
        f.render_widget(Paragraph::new(lines_bot), bot_info);
    } else {
        let mut all_lines = lines_top;
        all_lines.extend(lines_bot);
        f.render_widget(Paragraph::new(all_lines), inner);
    }

    // Speed
    let fmt = |v: Option<f64>, unit: &str, prec: usize| match v {
        Some(x) => format!("{x:.prec$} {unit}"),
        None => "-".to_string(),
    };
    let speed = vec![
        kv(
            "Answer",
            vec![
                Span::styled(fmt(sum.decode_tps, "tok/s", 1), Style::new().bold()),
                Span::styled("  generating the reply", Style::new().fg(DIM)),
            ],
        ),
        kv(
            "Prompt",
            vec![
                Span::styled(fmt(sum.prompt_tps, "tok/s", 0), Style::new().bold()),
                Span::styled("  reading new prompt text", Style::new().fg(DIM)),
            ],
        ),
        kv(
            "1st token",
            vec![
                Span::styled(
                    fmt(sum.ttft_ms.map(|m| m / 1000.0), "s", 2),
                    Style::new().bold(),
                ),
                Span::styled("  wait before the reply starts", Style::new().fg(DIM)),
            ],
        ),
        kv(
            "Accepted",
            vec![
                Span::styled(
                    fmt(sum.acceptance.map(|a| a * 100.0), "%", 0),
                    Style::new().bold(),
                ),
                Span::styled("  drafted tokens kept", Style::new().fg(DIM)),
            ],
        ),
    ];
    f.render_widget(
        Paragraph::new(speed)
            .block(Block::bordered().title(format!(" Speed, last {} requests ", sum.n))),
        speed_area,
    );

    // Slots
    let slots_title = format!(" Slots ({}) ", s.n_parallel);
    let slots_block = Block::bordered().title(slots_title);
    let slots_inner = slots_block.inner(slots_area);
    f.render_widget(slots_block, slots_area);

    let row_constraints = vec![Constraint::Length(1); n_slots];
    let slot_rows = Layout::vertical(row_constraints).split(slots_inner);

    for (slot, row_area) in s.slots.iter().zip(slot_rows.iter().copied()) {
        let (status_text, status_col) = if slot.name.starts_with("Main") {
            if slot.ctx_in_use > 0 {
                ("● cached", DIM)
            } else {
                ("● empty", DIM)
            }
        } else {
            match slot.status {
                SlotStatus::Idle => ("● idle", DIM),
                SlotStatus::Prefill => ("● prefill", WARN),
                SlotStatus::Decoding => ("● decoding", GOOD),
            }
        };

        let [id_area, gauge_area, cap_area, stats_area] = Layout::horizontal([
            Constraint::Length(21),
            Constraint::Min(20),
            Constraint::Length(1),
            Constraint::Length(65),
        ])
        .areas(row_area);

        // Slot ID & Status
        let id_line = Line::from(vec![
            Span::styled(format!(" {}", slot.name), Style::new().bold()),
            Span::raw("  "),
            Span::styled(status_text, Style::new().fg(status_col)),
        ]);
        f.render_widget(Paragraph::new(id_line), id_area);

        // Progress bar with context window and cache reuse
        let ratio = if slot.ctx_max > 0 {
            (slot.ctx_in_use as f64 / slot.ctx_max as f64).min(1.0)
        } else {
            0.0
        };
        let (ratio, face_text) = match slot.status {
            SlotStatus::Prefill => {
                let target = slot.prompt_tokens.max(slot.ctx_in_use);
                // The bar counts ingested tokens - the very numerator the
                // intake rate divides by the clock - and nothing else.  The
                // pool grants a large prompt's full cell bracket the moment
                // it admits, before the engine has swallowed a single
                // chunk, so credit the reservation and the row screams
                // `prefilled 100%` for seconds, then slumps to single
                // digits when the first progress line lands.  A checkpoint
                // restore passes for true all the same: its recount lands
                // with the next progress line, under one refresh away.
                let done = slot.gen_tokens;
                let prefill_pct = if target > 0 {
                    ((done as f64 / target as f64) * 100.0).min(100.0)
                } else {
                    0.0
                };
                let p_ratio = if target > 0 {
                    (done as f64 / target as f64).min(1.0)
                } else {
                    0.0
                };
                let remaining = target.saturating_sub(done);
                // The server divides done/total by the rate measured in the
                // same pass it reported them, so its estimate is coherent.
                // The client-side division survives only for servers that
                // predate the field; it can no longer inherit a rate from a
                // different sample than the progress it describes.
                let eta = slot
                    .prefill_eta_s
                    .or_else(|| {
                        slot.prompt_tps
                            .filter(|r| *r > 0.0)
                            .map(|r| remaining as f64 / r)
                    })
                    .filter(|s_left| *s_left >= 1.0);
                let text = match eta {
                    Some(s_left) => {
                        let eta_str = if s_left >= 60.0 {
                            format!("{}m {:.0}s left", (s_left / 60.0).floor(), s_left % 60.0)
                        } else {
                            format!("{:.0}s left", s_left)
                        };
                        format!(
                            "{} of {} prefilled ({:.0}%, {eta_str})",
                            fmt_tokens(done),
                            fmt_tokens(target),
                            prefill_pct,
                        )
                    }
                    None => format!(
                        "{} of {} prefilled ({:.0}%)",
                        fmt_tokens(done),
                        fmt_tokens(target),
                        prefill_pct
                    ),
                };
                (p_ratio, text)
            }
            SlotStatus::Decoding => {
                let text = if slot.cache_reused > 0 && slot.prompt_tokens > 0 {
                    let hit_pct =
                        ((slot.cache_reused as f64 / slot.prompt_tokens as f64) * 100.0).min(100.0);
                    format!(
                        "{} of {} ({:.0}%) · {:.0}% cache hit",
                        fmt_tokens(slot.ctx_in_use),
                        fmt_tokens(slot.ctx_max),
                        ratio * 100.0,
                        hit_pct
                    )
                } else {
                    format!(
                        "{} of {} ({:.0}%)",
                        fmt_tokens(slot.ctx_in_use),
                        fmt_tokens(slot.ctx_max),
                        ratio * 100.0
                    )
                };
                (ratio, text)
            }
            SlotStatus::Idle => {
                let text = if slot.ctx_in_use > 0 {
                    format!(
                        "{} of {} ({:.0}%) [cached]",
                        fmt_tokens(slot.ctx_in_use),
                        fmt_tokens(slot.ctx_max),
                        ratio * 100.0
                    )
                } else {
                    format!("0 of {} (0%)", fmt_tokens(slot.ctx_max))
                };
                (ratio, text)
            }
        };
        let g_col = match slot.status {
            SlotStatus::Decoding => ACCENT,
            SlotStatus::Prefill => WARN,
            SlotStatus::Idle => DIM,
        };
        f.render_widget(
            Gauge::default()
                .ratio(ratio)
                .label(face_text)
                .gauge_style(Style::new().fg(g_col).bg(Color::Indexed(236))),
            gauge_area,
        );
        f.render_widget(
            Paragraph::new(Span::styled("│", Style::new().fg(DIM))),
            cap_area,
        );

        // Stats: prefill rate, decode rate, 1st token, MTP hits. Fields are
        // right-aligned inside fixed widths, and the server-side caps keep the
        // values inside them, so a rate can no longer widen its field and drag
        // every unit label after it (261111 t/s once did).
        let p_num = slot
            .prompt_tps
            .map(|v| format!("{v:>6.0}"))
            .unwrap_or_else(|| "     -".into());
        let d_num = slot
            .decode_tps
            .map(|v| format!("{v:>6.1}"))
            .unwrap_or_else(|| "     -".into());
        let ttft_num = slot
            .ttft_ms
            .map(|ms| {
                let s = ms / 1000.0;
                if s < 100.0 {
                    format!("{s:>5.2}")
                } else {
                    format!("{s:>5.0}")
                }
            })
            .unwrap_or_else(|| "    -".into());
        let mtp_num = slot
            .acceptance
            .map(|a| format!("{:>3.0}%", a * 100.0))
            .unwrap_or_else(|| " --%".into());

        let is_decoding = slot.status == SlotStatus::Decoding;
        let is_prefilling = slot.status == SlotStatus::Prefill;
        let is_idle = slot.status == SlotStatus::Idle;

        let num_style = if is_idle {
            Style::new().fg(DIM)
        } else {
            Style::default()
        };

        let d_style = if is_decoding {
            Style::new().bold()
        } else {
            Style::new().fg(DIM)
        };

        let p_style = if is_prefilling {
            Style::new().bold().fg(WARN)
        } else {
            Style::new().fg(DIM)
        };

        let stats_line = if slot.name.starts_with("Main") {
            Line::from(vec![Span::styled(
                "  shared prompt prefix cache (reused across slots)",
                Style::new().fg(DIM),
            )])
        } else {
            Line::from(vec![
                Span::styled("  prefill ", Style::new().fg(DIM)),
                Span::styled(p_num, p_style),
                Span::styled(" t/s", Style::new().fg(DIM)),
                Span::styled("   decode ", Style::new().fg(DIM)),
                Span::styled(d_num, d_style),
                Span::styled(" t/s", Style::new().fg(DIM)),
                Span::styled("  1st ", Style::new().fg(DIM)),
                Span::styled(ttft_num, num_style),
                Span::styled(" s", Style::new().fg(DIM)),
                Span::styled("   MTP ", Style::new().fg(DIM)),
                Span::styled(mtp_num, num_style),
                Span::raw(" "),
            ])
        };
        f.render_widget(Paragraph::new(stats_line), stats_area);
    }

    // Recent requests
    let header = TRow::new([
        "slot",
        "prompt",
        "reused",
        "answer",
        "prompt tok/s",
        "answer tok/s",
        "1st token",
        "vision",
        "accepted",
        "end",
    ])
    .style(Style::new().fg(DIM));
    let rows: Vec<TRow> = s
        .recent
        .iter()
        .take(bottom.height.saturating_sub(3) as usize)
        .map(|r| {
            TRow::new(vec![
                Cell::from(r.slot.to_string()),
                Cell::from(fmt_tokens(r.prompt_tokens)),
                Cell::from(fmt_tokens(r.reused)),
                Cell::from(fmt_tokens(r.output_tokens)),
                Cell::from(
                    r.prompt_tps()
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "-".into()),
                ),
                Cell::from(
                    r.decode_tps()
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "-".into()),
                ),
                Cell::from(if r.ttft_ms > 0.0 {
                    format!("{:.2} s", r.ttft_ms / 1000.0)
                } else {
                    "-".into()
                }),
                // Engine-measured time inside the vision path for this
                // request; a dash means the request carried no pictures.
                Cell::from(if r.vision_ms > 0.0 {
                    format!("{:.0} ms", r.vision_ms)
                } else {
                    "-".into()
                }),
                Cell::from(
                    r.acceptance()
                        .map(|a| format!("{:.0}%", a * 100.0))
                        .unwrap_or_else(|| "-".into()),
                ),
                Cell::from(r.finish.clone()),
            ])
        })
        .collect();
    let widths = [
        Constraint::Length(5),
        Constraint::Length(8),
        Constraint::Length(8),
        Constraint::Length(7),
        Constraint::Length(13),
        Constraint::Length(13),
        Constraint::Length(10),
        Constraint::Length(8),
        Constraint::Length(9),
        Constraint::Min(6),
    ];
    let title = if s.recent.is_empty() {
        " Recent requests (none yet) ".to_string()
    } else {
        " Recent requests, newest first ".to_string()
    };
    f.render_widget(
        Table::new(rows, widths)
            .header(header)
            .block(Block::bordered().title(title)),
        bottom,
    );
}

fn draw_models(f: &mut Frame, area: Rect, app: &App) {
    let [list, detail] = Layout::vertical([
        Constraint::Length(MODELS.len() as u16 + 3),
        Constraint::Min(6),
    ])
    .areas(area);
    let served = app.served_id();
    let header = TRow::new([
        "",
        "Model",
        "Engine",
        "Weights",
        "Context",
        "On this server",
    ])
    .style(Style::new().fg(DIM));
    let rows: Vec<TRow> = MODELS
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let status = if served == Some(m.id) {
                Span::styled("● serving", Style::new().fg(GOOD).bold())
            } else {
                match app.available.get(m.id) {
                    Some(true) => Span::raw("installed"),
                    Some(false) => Span::styled("not installed", Style::new().fg(DIM)),
                    None => Span::styled("?", Style::new().fg(DIM)),
                }
            };
            let ctx = m
                .option("context")
                .map(|o| o.default_choice().label)
                .unwrap_or("-");
            let weights = m.weights.split(',').next().unwrap_or(m.weights);
            let weights = weights.split(" (").next().unwrap_or(weights).to_string();
            let row = TRow::new(vec![
                Cell::from(if i == app.model_cursor { "▸" } else { " " }),
                Cell::from(m.name),
                Cell::from(m.engine),
                Cell::from(weights),
                Cell::from(ctx),
                Cell::from(status),
            ]);
            if i == app.model_cursor {
                row.style(Style::new().add_modifier(Modifier::REVERSED))
            } else {
                row
            }
        })
        .collect();
    let widths = [
        Constraint::Length(1),
        Constraint::Length(20),
        Constraint::Length(9),
        Constraint::Length(34),
        Constraint::Length(8),
        Constraint::Min(10),
    ];
    f.render_widget(
        Table::new(rows, widths)
            .header(header)
            .block(Block::bordered().title(" Choose a model ")),
        list,
    );

    let m = &MODELS[app.model_cursor];
    let saved = app.settings.models.get(m.id).map(|s| s.len()).unwrap_or(0);
    let lines = vec![
        Line::from(Span::styled(m.summary, Style::new().bold())),
        Line::from(""),
        kv("Drafter", vec![Span::raw(m.drafter)]),
        kv("Weights", vec![Span::raw(m.weights)]),
        kv(
            "Memory",
            vec![Span::raw(format!(
                "keep at least {} GiB free while serving",
                m.min_free_gib
            ))],
        ),
        kv("License", vec![Span::raw(m.license)]),
        kv("Fast", vec![Span::raw(m.fast_note)]),
        kv(
            "Preset",
            vec![Span::raw(if saved == 0 {
                "our tuned defaults".to_string()
            } else {
                format!("our tuned defaults + {saved} change(s) you saved")
            })],
        ),
        Line::from(""),
        Line::from(Span::styled(
            "Enter: open its tuning panel. Applying there switches the server to it.",
            Style::new().fg(DIM),
        )),
    ];
    f.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: true })
            .block(Block::bordered().title(format!(" {} ", m.name))),
        detail,
    );
}

fn value_label(app: &App, row: Row) -> (String, bool) {
    let spec = app.spec();
    match row {
        Row::Level => {
            let cur = app.level();
            let parts: Vec<String> = Level::ALL
                .iter()
                .map(|l| {
                    if Some(*l) == cur {
                        format!("[{}]", l.label())
                    } else {
                        l.label().to_string()
                    }
                })
                .collect();
            let text = if cur.is_none() {
                format!("Custom   ({})", parts.join(" · "))
            } else {
                parts.join(" · ")
            };
            (text, cur == Some(Level::Balanced))
        }
        Row::Opt(o) => {
            let v = spec.value(&app.draft, o.id).unwrap_or(o.default);
            let label = o.choice(v).map(|c| c.label).unwrap_or(v).to_string();
            (label, v == o.default)
        }
        Row::Bind => {
            let b = app.bind_choice();
            (b.label().to_string(), b == app.served_bind())
        }
        Row::Key => {
            let has = app.snapshot.as_ref().map(|s| s.api_key).unwrap_or(false);
            let t = match (app.gen_key, has) {
                (true, _) => "Generate a new key",
                (false, true) => "Keep the current key",
                (false, false) => "None",
            };
            (t.to_string(), !app.gen_key)
        }
    }
}

fn row_label(row: Row) -> &'static str {
    match row {
        Row::Level => "Accuracy ↔ Speed",
        Row::Opt(o) => o.label,
        Row::Bind => "Network access",
        Row::Key => "API key",
    }
}

fn draw_tuning(f: &mut Frame, area: Rect, app: &App) {
    let spec = app.spec();
    let rows = app.rows();
    let served = app.served_id() == Some(spec.id);
    let mut lines: Vec<Line> = Vec::new();
    let mut last_group: Option<&str> = None;
    for (i, row) in rows.iter().enumerate() {
        let group = match row {
            Row::Level => "Accuracy",
            Row::Opt(o) => match o.group {
                Group::Common => "Common",
                Group::Accuracy => "Accuracy",
                Group::Advanced => "Advanced",
            },
            Row::Bind | Row::Key => "Server",
        };
        if last_group != Some(group) {
            if last_group.is_some() {
                lines.push(Line::from(""));
            }
            lines.push(Line::from(Span::styled(
                format!(" {group}"),
                Style::new().fg(ACCENT).bold(),
            )));
            last_group = Some(group);
        }
        let (val, is_default) = value_label(app, *row);
        let inactive = matches!(row, Row::Opt(o) if !spec.active(&app.draft, o));
        let selected = i == app.tune_cursor;
        let mark = match (row, is_default) {
            (Row::Bind | Row::Key, true) => "  current",
            (_, true) => "  our tuned default",
            (_, false) => "  changed",
        };
        let mut style = Style::new();
        if inactive {
            style = style.fg(DIM);
        }
        let mut spans = vec![
            Span::raw(if selected { " ▸ " } else { "   " }),
            Span::styled(format!("{:<30}", row_label(*row)), style),
            Span::styled(
                format!("‹ {val} ›"),
                if selected {
                    style.add_modifier(Modifier::REVERSED)
                } else {
                    style.bold()
                },
            ),
        ];
        if inactive {
            spans.push(Span::styled(
                "  (needs speculative decoding)",
                Style::new().fg(DIM),
            ));
        } else if *row != Row::Level || !is_default {
            spans.push(Span::styled(
                mark,
                Style::new().fg(if is_default { DIM } else { WARN }),
            ));
        } else {
            spans.push(Span::styled("  recommended", Style::new().fg(DIM)));
        }
        if let Row::Opt(o) = row {
            if o.choices
                .iter()
                .any(|c| c.value != o.default && app.missing_file(o.id, c.value).is_some())
            {
                spans.push(Span::styled(
                    "  (weights not installed)",
                    Style::new().fg(DIM),
                ));
            }
            if o.quality == Quality::Reduced && !is_default {
                spans.push(Span::styled(
                    "  ! may lower quality",
                    Style::new().fg(WARN).bold(),
                ));
            }
        }
        lines.push(Line::from(spans));
    }
    let [banner, list, detail] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(lines.len() as u16 + 2),
        Constraint::Min(6),
    ])
    .areas(area);

    let banner_line = if app.snapshot.is_some() && !app.control_enabled() {
        Line::from(Span::styled(
            " Read-only: this server does not accept changes (start talus-server with --control-dir).",
            Style::new().fg(WARN),
        ))
    } else if served {
        Line::from(vec![
            Span::raw(" "),
            Span::styled(spec.name, Style::new().bold()),
            Span::styled("  ● serving now", Style::new().fg(GOOD)),
        ])
    } else {
        Line::from(vec![
            Span::raw(" "),
            Span::styled(spec.name, Style::new().bold()),
            Span::styled(
                "  not serving: applying switches the server to it",
                Style::new().fg(WARN),
            ),
        ])
    };
    f.render_widget(Paragraph::new(banner_line), banner);

    f.render_widget(
        Paragraph::new(lines).block(Block::bordered().title(format!(" Tuning: {} ", spec.name))),
        list,
    );

    let row = app.current_row();
    let detail_lines: Vec<Line> = match row {
        Row::Level => vec![
            Line::from(Span::styled(
                "How exact or fast the model runs. Each level sets the Accuracy options below.",
                Style::new().bold(),
            )),
            Line::from(""),
            kv("Reference", vec![Span::raw(spec.reference_note)]),
            kv(
                "Balanced",
                vec![Span::raw("Our release defaults: the recommended level.")],
            ),
            kv(
                "Fast",
                if app.fast_unavailable() {
                    vec![Span::raw(
                        "Its weights file is not installed next to the model, so Fast is the same as Balanced.",
                    )]
                } else {
                    vec![Span::styled(
                        spec.fast_note,
                        Style::new().fg(if spec.has_fast() { WARN } else { Color::Reset }),
                    )]
                },
            ),
        ],
        Row::Opt(o) => {
            let def = o.default_choice().label;
            let mut v = vec![
                Line::from(Span::styled(o.description, Style::new().bold())),
                Line::from(""),
                kv(
                    "Default",
                    vec![Span::raw(format!("{def} (our tuned default)"))],
                ),
                kv("Trade-off", vec![Span::raw(o.tradeoff)]),
                kv(
                    "Output",
                    vec![Span::styled(
                        o.quality.label(),
                        Style::new().fg(match o.quality {
                            Quality::Exact => GOOD,
                            Quality::Gated => Color::Reset,
                            Quality::Reduced => WARN,
                        }),
                    )],
                ),
                kv("Switch", vec![Span::styled(o.switch, Style::new().fg(DIM))]),
            ];
            for c in o.choices.iter().filter(|c| c.value != o.default) {
                if let Some(f) = app.missing_file(o.id, c.value) {
                    v.push(kv(
                        "Weights",
                        vec![Span::styled(
                            format!("not installed: {f}"),
                            Style::new().fg(WARN),
                        )],
                    ));
                }
            }
            if !spec.active(&app.draft, o) {
                v.push(Line::from(Span::styled(
                    "Has no effect while speculative decoding is off.",
                    Style::new().fg(DIM),
                )));
            }
            v
        }
        Row::Bind => vec![
            Line::from(Span::styled(
                "Who can reach the server.",
                Style::new().bold(),
            )),
            Line::from(""),
            kv(
                "Local",
                vec![Span::raw(
                    "127.0.0.1: only programs on this computer (the default).",
                )],
            ),
            kv(
                "Network",
                vec![Span::raw(
                    "0.0.0.0: other computers on your network too. Needs an API key.",
                )],
            ),
        ],
        Row::Key => vec![
            Line::from(Span::styled(
                "The password clients send with each request.",
                Style::new().bold(),
            )),
            Line::from(""),
            kv(
                "Generate",
                vec![Span::raw(
                    "Makes a new random key, shows it once and saves it for this TUI.",
                )],
            ),
            kv(
                "Note",
                vec![Span::raw(
                    "A key set with TALUS_API_KEY or STRATA_API_KEY in the service environment wins.",
                )],
            ),
        ],
    };
    f.render_widget(
        Paragraph::new(detail_lines)
            .wrap(Wrap { trim: true })
            .block(Block::bordered().title(format!(" {} ", row_label(row)))),
        detail,
    );
}

/// Render the current state as plain text (for docs screenshots and tests).
pub fn render_to_string(app: &App, url: &str, width: u16, height: u16) -> String {
    let backend = ratatui::backend::TestBackend::new(width, height);
    let mut term = ratatui::Terminal::new(backend).expect("test backend");
    term.draw(|f| draw(f, app, url)).expect("draw");
    let buf = term.backend().buffer();
    let mut out = String::new();
    for y in 0..height {
        let mut line = String::new();
        for x in 0..width {
            line.push_str(buf[(x, y)].symbol());
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

fn status_color(s: talus_bench_core::gates::GateStatus) -> Color {
    use talus_bench_core::gates::GateStatus::*;
    match s {
        Pass => GOOD,
        Warn | NotRun | NotSupported => WARN,
        Fail => BAD,
    }
}

fn draw_bench(f: &mut Frame, area: Rect, app: &App) {
    let b = &app.bench;
    let spec = app.served_id().and_then(talus_presets::model);
    let name = spec
        .map(|m| m.name.to_string())
        .or_else(|| app.snapshot.as_ref().map(|s| s.model.clone()))
        .unwrap_or_else(|| "(not connected)".into());
    let control = app.control_enabled();
    let [top, mid, bottom] = Layout::vertical([
        Constraint::Length(6),
        Constraint::Length(4),
        Constraint::Min(4),
    ])
    .areas(area);

    let cand = if control && spec.is_some() {
        format!(
            "Balanced (reference) vs {} (candidate)",
            b.level_for(spec).label()
        )
    } else {
        "served settings twice (read-only server: repeatability check)".to_string()
    };
    let lines = vec![
        kv("Model", vec![Span::styled(name, Style::new().bold())]),
        kv(
            "Compare",
            vec![
                Span::raw(cand),
                Span::styled("   l to change", Style::new().fg(DIM)),
            ],
        ),
        kv(
            "Tasks",
            vec![Span::raw(
                "json_schema 20 + gsm8k 20 per setting · temperature 0 · paired by case",
            )],
        ),
        kv(
            "Gates",
            vec![Span::raw(
                "accuracy loss (paired bootstrap CI) · JSON validity rate · min 20 cases",
            )],
        ),
    ];
    f.render_widget(
        Paragraph::new(lines)
            .block(Block::bordered().title(" Bench: quality smoke (talus-bench) ")),
        top,
    );

    let block = Block::bordered().title(" Progress ");
    let inner = block.inner(mid);
    f.render_widget(block, mid);
    let [pl, pg] = Layout::vertical([Constraint::Length(1), Constraint::Length(1)]).areas(inner);
    let phase = if b.running || !b.phase.is_empty() {
        b.phase.clone()
    } else {
        "idle: press s to start".into()
    };
    f.render_widget(
        Paragraph::new(Line::from(vec![Span::styled(
            format!(" {phase}"),
            Style::new().fg(if b.running { ACCENT } else { DIM }),
        )])),
        pl,
    );
    let ratio = if b.total > 0 {
        (b.done as f64 / b.total as f64).min(1.0)
    } else {
        0.0
    };
    let label = if b.total > 0 {
        format!(
            "{} {}/{} · pass {} · fail {}",
            b.model, b.done, b.total, b.passes, b.fails
        )
    } else {
        String::new()
    };
    f.render_widget(
        Gauge::default()
            .ratio(ratio)
            .label(label)
            .gauge_style(Style::new().fg(ACCENT).bg(Color::Black)),
        pg,
    );

    let mut out: Vec<Line> = Vec::new();
    if let Some(e) = &b.error {
        out.push(Line::from(Span::styled(
            format!(" stopped: {e}"),
            Style::new().fg(BAD),
        )));
    }
    if let Some(r) = &b.result {
        for v in &r.verdicts {
            out.push(Line::from(vec![
                Span::raw(format!(" {:<12}", v.candidate_id)),
                Span::styled(
                    format!("{:<14}", v.overall.as_str()),
                    Style::new().fg(status_color(v.overall)).bold(),
                ),
                Span::raw(v.reasons.join("; ")),
            ]));
            for g in &v.gates {
                let val = g
                    .value
                    .map(|x| format!("{x:.1}{}", talus_bench_core::gates::unit(&g.kind)))
                    .unwrap_or_default();
                let iv = g
                    .interval
                    .map(|i| format!(" [{:.1}, {:.1}]", i.lo, i.hi))
                    .unwrap_or_default();
                out.push(Line::from(vec![
                    Span::raw("   "),
                    Span::styled(
                        format!("{:<14}", g.status.as_str()),
                        Style::new().fg(status_color(g.status)),
                    ),
                    Span::raw(format!("{:<28} {val}{iv}  n={}", g.gate, g.n)),
                ]));
            }
        }
        out.push(Line::from(Span::styled(
            format!(" report: {}", r.dir.join("report.md").display()),
            Style::new().fg(DIM),
        )));
    }
    let room = bottom.height.saturating_sub(2) as usize;
    if out.len() < room {
        let n = room - out.len();
        let start = b.log.len().saturating_sub(n);
        for l in b.log.iter().skip(start) {
            out.push(Line::from(Span::styled(
                format!(" {l}"),
                Style::new().fg(DIM),
            )));
        }
    }
    let title = if b.result.is_some() {
        " Result "
    } else {
        " Log "
    };
    f.render_widget(
        Paragraph::new(out)
            .wrap(Wrap { trim: false })
            .block(Block::bordered().title(title)),
        bottom,
    );
}

/// "N served · R running · W waiting", plus engine crashes/restarts and why it is down, when there were any.
fn requests_line(s: &Snapshot) -> Vec<Span<'static>> {
    // The first figure is the engine's own counter: streams that have crossed
    // the engine's door, a count held up across yield and park, so a leg that
    // gave way mid-decode keeps counting while it holds no slot - this can
    // exceed the slot count. The second is every accepted stream minus that:
    // requests the server holds but has not yet handed over, waiting *for the
    // engine* in the strict sense. Parked legs are not in it; they are inside.
    // Actual hardware occupancy is the Slots pane and its "(N slots active)".
    // The two counts can legitimately disagree for a moment's wind-down:
    // a cancelled stream leaves the server's books the instant the cancel
    // lands, but it keeps its slot - and the engine's breath - until the
    // engine's own `BDONE` retires it. Neither count lies; together they
    // date the discrepancy, so the pane states both when they differ
    // rather than letting the reader audit the arithmetic alone.
    let busy_slots = s
        .slots
        .iter()
        .filter(|sl| sl.status != SlotStatus::Idle)
        .count();
    let mut v = vec![Span::raw(format!(
        "{} served · {} in engine · {} waiting{}",
        s.totals.requests,
        s.running,
        s.queued,
        if (busy_slots as u64) == s.running {
            String::new()
        } else {
            format!(" ({} slots busy)", busy_slots)
        }
    ))];
    if s.engine_crashes > 0 {
        v.push(Span::styled(
            format!(
                "   engine crashes {} · restarts {}",
                s.engine_crashes, s.engine_restarts
            ),
            Style::new().fg(WARN),
        ));
    }
    if let Some(why) = &s.engine_down {
        v.push(Span::styled(
            format!("   down: {why}"),
            Style::new().fg(BAD),
        ));
    }
    v
}
