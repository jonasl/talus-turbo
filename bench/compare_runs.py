#!/usr/bin/env python3
"""Compare two or more run_suite summary.json files.

Usage:
  # 2-run delta + noise-band verdict table:
  compare_runs.py BASE.json CAND.json [--out report.md]

  # N-run side-by-side comparison table with bold winner highlighting:
  compare_runs.py --table A.json B.json C.json [...] [--out report.md]
  compare_runs.py A.json B.json C.json [...]           # auto-selects --table for >= 3 files

Checks metadata (`timing_mode`, `depth_via`, `parallel_mode`, `model`) across runs and
flags any methodology mismatches so apples-to-apples comparisons stay honest.
"""
import argparse, json, sys

BANDS = {
    "chat": 3.0, "code": 3.5, "edit": 2.5,
    "pp2k": 6.0, "pp32k": 5.0,
    "tg": 4.0, "ttft": 6.0, "itl": 4.0,
    "parallel": 5.0, "vision": 5.0,
}
DEFAULT_BAND = 5.0


def normalize_key(path):
    """Map legacy keys (tg2000K/tg32000K) to canonical keys (tg2k/tg32k)."""
    return (
        path.replace("/tg2000K", "/tg2k")
        .replace("/tg32000K", "/tg32k")
        .replace("/pp2000K", "/pp2k")
        .replace("/pp32000K", "/pp32k")
    )


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}/{k}" if prefix else str(k)))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[normalize_key(prefix)] = d
    return out


def band_for(path):
    p = path.lower()
    if "chat" in p: return BANDS["chat"]
    if "code" in p: return BANDS["code"]
    if "edit" in p: return BANDS["edit"]
    if "pp2k" in p: return BANDS["pp2k"]
    if "pp32k" in p: return BANDS["pp32k"]
    if "/tg" in p or "tg2k" in p or "tg32k" in p: return BANDS["tg"]
    if "ttft" in p: return BANDS["ttft"]
    if "itl" in p: return BANDS["itl"]
    if "parallel" in p: return BANDS["parallel"]
    if "vision" in p: return BANDS["vision"]
    return DEFAULT_BAND


def is_latency(path):
    p = path.lower()
    return (
        "ttft" in p or "wall" in p or "_ms" in p or "vision_ms" in p
        or "prompt_ms" in p or "decode_ms" in p or "itl" in p
    )


def check_methodology(metas):
    warnings = []
    for field in ("timing_mode", "depth_via", "parallel_mode", "model"):
        vals = [m.get(field) or "(legacy/unset)" for m in metas]
        if len(set(vals)) > 1:
            detail = ", ".join(f"{m.get('label', '?')}={v}" for m, v in zip(metas, vals))
            warnings.append(f"`{field}` differs: {detail}")
    return warnings


def extract_headline(meta):
    """Extract ordered (label, value, unit, lower_is_better) rows from a summary.json."""
    c = meta.get("cells") or {}
    t = meta.get("ttft") or {}
    dd = {normalize_key("/" + k).lstrip("/"): v for k, v in (c.get("decode_depth") or {}).items()}
    pp = {normalize_key("/" + k).lstrip("/"): v for k, v in (c.get("prompt") or {}).items()}
    rows = []

    def add(name, val, unit, lower=False):
        rows.append((name, val, unit, lower))

    for mix in ("chat", "code", "edit"):
        d = (c.get("decode") or {}).get(mix) or {}
        if d:
            add(f"{mix} decode", d.get("tg_tps"), "tok/s", False)
            add(f"{mix} TTFT med", d.get("ttft_med_ms"), "ms", True)
            add(f"{mix} TTFT p95", d.get("ttft_p95_ms"), "ms", True)

    for k in ("pp2k", "pp32k"):
        if k in pp:
            add(f"{k} prompt", pp.get(k), "tok/s", False)
            if t.get(k) is not None:
                add(f"{k} TTFT med", t.get(k), "ms", True)

    for k in ("tg2k", "tg32k"):
        if k in dd:
            add(f"{k} decode", dd.get(k), "tok/s", False)

    if t.get("c_warm") is not None:
        add("c_warm TTFT", t.get("c_warm"), "ms", True)

    par = c.get("parallel") or {}
    for lvl in sorted(par, key=lambda x: int(x)):
        a = par[lvl] or {}
        add(f"parallel x{lvl} agg", a.get("agg_tps"), "tok/s", False)
        add(f"parallel x{lvl} per-req", a.get("per_req_tps_med"), "tok/s", False)
        add(f"parallel x{lvl} TTFT p95", a.get("ttft_p95_ms"), "ms", True)

    v = c.get("vision") or {}
    if v.get("solo"):
        solo = v["solo"]
        add("vision solo decode", (solo.get("agg") or {}).get("per_req_tps_med"), "tok/s", False)
        add("vision solo cold TTFT", (solo.get("cold_first") or {}).get("ttft_p50_ms"), "ms", True)
        add("vision solo warm TTFT", (solo.get("warm_med") or {}).get("ttft_p50_ms"), "ms", True)
    if v.get("batch"):
        conc = v["batch"].get("concurrency")
        ba = v["batch"].get("agg") or {}
        add(f"vision batch x{conc} agg", ba.get("agg_tps"), "tok/s", False)
        add(f"vision batch x{conc} TTFT p95", ba.get("ttft_p95_ms"), "ms", True)
    return rows


def render_diff(bl, cl):
    base = flatten(bl.get("cells", bl))
    cand = flatten(cl.get("cells", cl))
    # Skip server_diag/tokens/n_ok counters in verdict summary; keep primary speed & latency cells.
    skip_sub = ("server_diag/", "/tokens", "/n_ok", "/n_total", "/concurrency", "/srv_", "ttft_srv_")
    rows = []
    for path in sorted(set(base) & set(cand)):
        if any(s in path for s in skip_sub):
            continue
        b, c = base[path], cand[path]
        if b == 0:
            continue
        delta = (c - b) / abs(b) * 100
        band = band_for(path)
        good = delta < 0 if is_latency(path) else delta > 0
        if abs(delta) <= band:
            verdict = "tie"
        elif good:
            verdict = "WIN"
        else:
            verdict = "REGRESSION"
        rows.append((path, b, c, round(delta, 1), band, verdict))

    warns = check_methodology([bl, cl])
    lines = [
        "# Benchmark comparison",
        "",
        f"- baseline: {bl.get('label')} ({bl.get('url')}, {bl.get('started')}, timing={bl.get('timing_mode') or 'legacy'}, depth={bl.get('depth_via')})",
        f"- candidate: {cl.get('label')} ({cl.get('url')}, {cl.get('started')}, timing={cl.get('timing_mode') or 'legacy'}, depth={cl.get('depth_via')})",
        "",
    ]
    if warns:
        lines.append("> **Methodology warning:** " + "; ".join(warns))
        lines.append("")
    lines += [
        "| metric | baseline | candidate | delta % | band % | verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    n_win = n_reg = 0
    for path, b, c, delta, band, verdict in rows:
        lines.append(f"| {path} | {b:.2f} | {c:.2f} | {delta:+.1f} | {band:.1f} | {verdict} |")
        n_win += verdict == "WIN"
        n_reg += verdict == "REGRESSION"
    lines += [
        "",
        f"**{n_win} wins, {n_reg} regressions, {len(rows) - n_win - n_reg} ties** across {len(rows)} metrics.",
    ]
    return "\n".join(lines) + "\n"


def render_table(metas):
    labels = [m.get("label") or f"run{i}" for i, m in enumerate(metas)]
    # Preserve order from first run, union with any extra rows from subsequent runs.
    ordered_names = []
    meta_maps = []
    unit_map = {}
    lower_map = {}
    for m in metas:
        rmap = {}
        for name, val, unit, lower in extract_headline(m):
            rmap[name] = val
            unit_map[name] = unit
            lower_map[name] = lower
            if name not in ordered_names:
                ordered_names.append(name)
        meta_maps.append(rmap)

    warns = check_methodology(metas)
    lines = ["# Side-by-side benchmark comparison", ""]
    for m in metas:
        lines.append(
            f"- **{m.get('label')}**: `{m.get('url')}` | model=`{m.get('model') or '-'}` | "
            f"timing=`{m.get('timing_mode') or 'legacy'}` | depth=`{m.get('depth_via')}` | {m.get('started')}"
        )
    lines.append("")
    if warns:
        lines.append("> **Methodology warning:** " + "; ".join(warns))
        lines.append("")

    header = "| Metric | " + " | ".join(labels) + " | Margin |"
    sep = "|---|" + "|".join("---:" for _ in labels) + "|---|"
    lines += [header, sep]

    wins = [0] * len(metas)
    for name in ordered_names:
        vals = [rm.get(name) for rm in meta_maps]
        valid = [(i, v) for i, v in enumerate(vals) if v is not None]
        if not valid:
            continue
        lower = lower_map[name]
        unit = unit_map[name]
        best_val = min(v for _, v in valid) if lower else max(v for _, v in valid)
        winners = [i for i, v in valid if v == best_val]
        if len(winners) == 1:
            wins[winners[0]] += 1

        # Compute margin vs runner-up
        note = ""
        if len(valid) >= 2:
            ordered = sorted(valid, key=lambda iv: iv[1], reverse=not lower)
            w_idx, w_val = ordered[0]
            r_idx, r_val = ordered[1]
            if r_val and w_val:
                if lower:
                    pct = (r_val - w_val) / r_val * 100.0
                    ratio = r_val / w_val
                    note = f"{labels[w_idx]} -{pct:.1f}% ({ratio:.2f}x faster)" if ratio >= 1.5 else f"{labels[w_idx]} -{pct:.1f}% vs {labels[r_idx]}"
                else:
                    pct = (w_val - r_val) / r_val * 100.0
                    ratio = w_val / r_val
                    note = f"{labels[w_idx]} +{pct:.1f}% ({ratio:.2f}x)" if ratio >= 1.5 else f"{labels[w_idx]} +{pct:.1f}% vs {labels[r_idx]}"

        cells_str = []
        for i, v in enumerate(vals):
            if v is None:
                cells_str.append("-")
            else:
                fmt = f"{v:.1f}" if unit == "ms" else f"{v:.2f}"
                cells_str.append(f"**{fmt}**" if i in winners else fmt)
        metric_label = f"{name} ({unit})" if unit else name
        lines.append(f"| {metric_label} | " + " | ".join(cells_str) + f" | {note} |")

    lines.append("")
    win_summary = ", ".join(f"**{l}**: {w}" for l, w in zip(labels, wins))
    lines.append(f"Row wins: {win_summary}.")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Compare run_suite summary.json files")
    p.add_argument("files", nargs="+", help="Two or more summary.json paths")
    p.add_argument("--table", action="store_true", help="Emit side-by-side table with winner highlighting")
    p.add_argument("--out", default="", help="Write markdown output to file")
    args = p.parse_args()

    metas = [json.load(open(f)) for f in args.files]
    if len(metas) < 2:
        sys.exit("compare_runs.py needs at least 2 summary.json files")

    report = render_table(metas) if (args.table or len(metas) >= 3) else render_diff(metas[0], metas[1])
    if args.out:
        with open(args.out, "w") as f:
            f.write(report)
    print(report)


if __name__ == "__main__":
    main()
