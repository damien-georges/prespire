#!/usr/bin/env python3
"""Build a self-contained, static Île-de-France forecast dashboard (dashboard.html).

Zero JavaScript and zero external URLs: the chart is rendered directly as static inline
SVG prioritizing Tiny MLP forecasts and their 80% forecast interval, with every timeline
segment labelled (2025-2026 test season, new season input, gap week, and live forecast).
"""

import argparse
import html
import json
import math
import sqlite3
import sys
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features import iso_week_code

IDF_REGION_CODE = "11"
DEFAULT_HISTORY_WEEKS = 65

FEATURE_SET_LABELS = {
    "core": "Past GP visits + annual season (core)",
    "core+weather": "Core + local weather",
    "core+sos": "Core + SOS Médecins calls",
    "core+weather+sos": "Core + weather + SOS Médecins",
    "core+holidays": "Core + French school holidays",
    "core+sos+holidays": "Core + SOS Médecins + holidays",
    "core+weather+sos+holidays": "All sources: core + weather + SOS + holidays",
}

STYLESHEET = """\
:root {
  color-scheme: light;
  --space-2xs: 4px; --space-xs: 8px; --space-sm: 12px; --space-md: 16px;
  --space-lg: 24px; --space-xl: 40px; --space-2xl: 64px;
  --text-xs: 0.8125rem; --text-sm: 0.875rem; --text-md: 1rem;
  --text-lg: 1.25rem; --text-xl: 1.5625rem; --text-2xl: 2rem;
  --text-display: clamp(2.5rem, 4.6vw, 4.4rem);
  --text-poster: clamp(3.4rem, 6.2vw, 5.75rem);
  --text-section: clamp(1.75rem, 2.2vw + 0.8rem, 2.6rem);
  --container: 1320px; --gutter: 48px; --gap-columns: 28px;
  --color-paper: oklch(97.5% 0.005 90);
  --color-paper-2: oklch(94.2% 0.006 90);
  --color-paper-3: oklch(90.5% 0.008 90);
  --color-ink: oklch(19% 0.022 266);
  --color-ink-2: oklch(31% 0.02 266);
  --color-muted: oklch(47% 0.016 266);
  --color-rule: oklch(86% 0.008 90);
  --color-field: oklch(44% 0.2 266);
  --color-field-rule: oklch(97.5% 0.005 90 / 0.35);
  --color-field-soft: oklch(44% 0.2 266 / 0.10);
  --color-mark: oklch(57% 0.215 29);
  --color-mark-soft: oklch(57% 0.215 29 / 0.16);
  --color-mark-edge: oklch(57% 0.215 29 / 0.65);
  --font-display: "Radio Canada Big", "Helvetica Neue", ui-sans-serif, system-ui, sans-serif;
  --font-body: "Radio Canada", "Helvetica Neue", ui-sans-serif, system-ui, sans-serif;
  --rule-hair: 1px;
  --tracking-display: -0.035em;
  --display-weight: 700;
}

*, *::before, *::after { box-sizing: border-box; }
html, body { margin: 0; padding: 0; overflow-x: clip; }
body {
  background: var(--color-paper);
  color: var(--color-ink);
  font-family: var(--font-body);
  font-size: var(--text-md);
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
::selection { background: var(--color-mark); color: var(--color-paper); }
:focus-visible { outline: 2px solid var(--color-field); outline-offset: 2px; }

h1, h2, .kpi-val, .forecast-hero-num, .forecast-band-val, .chart-takeaway strong {
  font-family: var(--font-display);
  font-weight: var(--display-weight);
}
h1, h2 {
  margin: 0;
  letter-spacing: var(--tracking-display);
  line-height: 1.02;
  text-wrap: balance;
}
p { margin: 0; text-wrap: pretty; }

.container {
  width: 100%;
  max-width: var(--container);
  margin-inline: auto;
  padding-inline: var(--gutter);
}
.num, .masthead-meta, table { font-variant-numeric: tabular-nums; }

/* Masthead */
.masthead {
  padding-block: var(--space-lg);
  border-bottom: var(--rule-hair) solid var(--color-rule);
}
.masthead-row {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: var(--space-md);
}
.wordmark {
  display: inline-grid;
  grid-template-columns: auto auto;
  column-gap: var(--space-sm);
  align-items: center;
  font-family: var(--font-display);
  line-height: 0.95;
}
.wordmark::before {
  content: "";
  grid-row: span 2;
  width: var(--space-lg);
  height: var(--space-lg);
  background: var(--color-mark);
}
.wordmark-strong { font-weight: var(--display-weight); }
.wordmark-light { color: var(--color-muted); }
.masthead-meta {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-lg);
  font-size: var(--text-sm);
  color: var(--color-ink-2);
}

/* Hero outlook sheet */
.outlook-sheet { position: relative; }
.outlook-field-bg {
  position: absolute;
  inset: 0 0 0 auto;
  width: 47%;
  background: var(--color-field);
}
.outlook-grid {
  position: relative;
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: var(--space-xl) var(--gap-columns);
  padding-block: var(--space-2xl);
  align-items: end;
}
.outlook-left {
  grid-column: 1 / span 6;
  display: flex;
  flex-direction: column;
  gap: var(--space-xl);
}
.region-heading { font-size: var(--text-display); line-height: 0.96; }
.outlook-summary {
  margin-top: var(--space-sm);
  font-size: var(--text-lg);
  line-height: 1.4;
  color: var(--color-ink-2);
  max-width: 38ch;
}
.kpi-pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  column-gap: var(--gap-columns);
  padding-top: var(--space-md);
  border-top: var(--rule-hair) solid var(--color-rule);
}
.kpi-label { font-size: var(--text-sm); color: var(--color-muted); margin-bottom: var(--space-2xs); }
.kpi-val-line { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--space-xs); }
.kpi-val { font-size: var(--text-2xl); line-height: 1.05; letter-spacing: var(--tracking-display); }
.kpi-unit { font-size: var(--text-sm); font-weight: 500; color: var(--color-muted); }
.kpi-sub { margin-top: var(--space-2xs); font-size: var(--text-sm); color: var(--color-muted); }

.outlook-right {
  grid-column: 8 / span 5;
  color: var(--color-paper);
  display: flex;
  flex-direction: column;
  gap: var(--space-lg);
  padding-left: var(--space-sm);
}
.outlook-right .kpi-label,
.outlook-right .kpi-sub { color: inherit; }
.forecast-hero-line { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--space-sm); }
.forecast-hero-num { font-size: var(--text-poster); line-height: 0.9; letter-spacing: -0.045em; }
.forecast-hero-unit { font-family: var(--font-display); font-size: var(--text-lg); font-weight: 500; line-height: 1.2; }
.forecast-delta { margin-top: var(--space-sm); font-weight: 500; }
.forecast-band-row {
  padding-top: var(--space-md);
  border-top: var(--rule-hair) solid var(--color-field-rule);
}
.forecast-band-val { font-size: var(--text-xl); line-height: 1.15; }

/* Notice strip */
.notice-band { background: var(--color-paper-2); padding-block: var(--space-md); }
.notice-inner {
  position: relative;
  padding-left: var(--space-lg);
  font-size: var(--text-sm);
  color: var(--color-ink-2);
  max-width: 96ch;
}
.notice-inner::before {
  content: "";
  position: absolute;
  left: 0;
  top: var(--space-2xs);
  width: var(--space-sm);
  height: var(--space-sm);
  background: var(--color-mark);
}
.notice-inner strong { color: var(--color-ink); font-weight: 600; }

/* Sections, chart & tables */
.section { padding-block: var(--space-2xl); }
.section--well { background: var(--color-paper-2); }
.section-head { margin-bottom: var(--space-lg); }
.section-head h2 { font-size: var(--text-section); }
.section-note { margin-top: var(--space-xs); color: var(--color-ink-2); max-width: 70ch; }

.legend {
  display: flex;
  flex-wrap: wrap;
  gap: var(--space-sm) var(--space-lg);
  margin-bottom: var(--space-md);
  font-size: var(--text-sm);
  color: var(--color-ink-2);
}
.legend-item { display: inline-flex; align-items: center; gap: var(--space-xs); }
.swatch { display: inline-block; }
.swatch-pred { width: 22px; height: 3px; background: var(--color-mark); }
.swatch-pred-band { width: 16px; height: 10px; background: var(--color-mark-soft); border: var(--rule-hair) solid var(--color-mark); }
.swatch-obs { width: 20px; height: 2px; background: var(--color-field); }
.swatch-obs-band { width: 16px; height: 10px; background: var(--color-field-soft); border: var(--rule-hair) solid var(--color-field); }

svg.chart { width: 100%; height: auto; display: block; }

.chart-takeaway {
  margin-top: var(--space-lg);
  padding: var(--space-md) var(--space-lg);
  background: var(--color-paper-2);
  line-height: 1.55;
}
.chart-takeaway p { max-width: 72ch; }

.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: var(--text-sm); }
th, td { text-align: left; padding: var(--space-sm); border-bottom: var(--rule-hair) solid var(--color-rule); }
th { font-weight: 500; color: var(--color-muted); border-bottom: 2px solid var(--color-ink); }
th.num, td.num { text-align: right; }
tbody tr.highlight td { font-weight: 700; }
tbody tr.highlight td:first-child { color: var(--color-mark); }

footer {
  padding-block: var(--space-xl);
  border-top: var(--rule-hair) solid var(--color-rule);
  font-size: var(--text-xs);
  color: var(--color-muted);
}

@media (max-width: 60rem) {
  :root { --gutter: 20px; --gap-columns: 16px; }
  .outlook-field-bg { display: none; }
  .outlook-left, .outlook-right { grid-column: 1 / span 12; }
  .outlook-right { background: var(--color-field); padding: var(--space-lg); }
}"""


def _open_ro(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _format_human_date(iso_date: str | None) -> str:
    if not iso_date:
        return "n/a"
    d = date.fromisoformat(iso_date)
    return f"{d.day} {d.strftime('%b %Y')}"


def _format_short_date(iso_date: str | None) -> str:
    if not iso_date:
        return ""
    d = date.fromisoformat(iso_date)
    return f"{d.day} {d.strftime('%b')}"


def _format_month_year(iso_date: str | None) -> str:
    if not iso_date:
        return ""
    return date.fromisoformat(iso_date).strftime("%b %y")


def _fmt(val: float | None, digits: int = 1) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/a"
    return f"{float(val):.{digits}f}"


def load_dashboard_payload(
    data_dir: Path,
    source: str = "rs_iqvia",
    history_weeks: int = DEFAULT_HISTORY_WEEKS,
) -> dict:
    """Query SQLite databases and JSON summaries for the Île-de-France flagship MLP outlook."""
    data_dir = Path(data_dir).resolve()
    feat_dir = data_dir / "features"
    results = json.loads((feat_dir / "results.json").read_text(encoding="utf-8"))
    summary = json.loads((feat_dir / "summary.json").read_text(encoding="utf-8"))

    sent_meta = summary["sources"]["sentinelles"]
    model_version = results.get("model_version", "v1.1")
    source_release = results.get("source_release", f"{sent_meta['source']}:{sent_meta['publication_version']}")

    # Query recent Île-de-France observations: ORDER BY week_start DESC LIMIT N, then reverse
    with closing(_open_ro(data_dir / "sentinelles.sqlite3")) as conn:
        obs_rows = conn.execute(
            """
            SELECT iso_week, week_start, incidence_per_100k, incidence_lower, incidence_upper
            FROM latest_observations
            WHERE source = ? AND geography = 'RDD' AND region_code = ?
            ORDER BY week_start DESC
            LIMIT ?
            """,
            (source, IDF_REGION_CODE, history_weeks),
        ).fetchall()
    obs_rows.reverse()
    observations = [
        {
            "iso_week": str(iso_wk),
            "week_start": str(wk_start),
            "inc100": None if inc is None else float(inc),
            "ci_low": None if lo is None else float(lo),
            "ci_high": None if hi is None else float(hi),
        }
        for iso_wk, wk_start, inc, lo, hi in obs_rows
    ]

    live_mlp: dict | None = None
    holdout_mlp: dict[str, dict] = {}
    with closing(_open_ro(data_dir / "forecasts.sqlite3")) as conn:
        live_row = conn.execute(
            """
            SELECT target_week, pred_inc100, pred_low80, pred_high80
            FROM forecasts
            WHERE fold_name = 'live'
              AND model_name = 'mlp'
              AND model_version = ?
              AND source_release = ?
              AND region_code = ?
            LIMIT 1
            """,
            (model_version, source_release, IDF_REGION_CODE),
        ).fetchone()
        if live_row:
            target_wk, pred, lo, hi = live_row
            live_mlp = {
                "target_week": str(target_wk),
                "pred_inc100": float(pred),
                "low80": None if lo is None else float(lo),
                "high80": None if hi is None else float(hi),
            }

        holdout_rows = conn.execute(
            """
            SELECT target_week, pred_inc100, pred_low80, pred_high80
            FROM forecasts
            WHERE fold_name = 'season_2025_2026_holdout'
              AND model_name = 'mlp'
              AND model_version = ?
              AND source_release = ?
              AND region_code = ?
            ORDER BY target_week
            """,
            (model_version, source_release, IDF_REGION_CODE),
        ).fetchall()
        for target_wk, pred, lo, hi in holdout_rows:
            holdout_mlp[str(target_wk)] = {
                "pred": float(pred),
                "low80": None if lo is None else float(lo),
                "high80": None if hi is None else float(hi),
            }

    latest_monday = date.fromisoformat(observations[-1]["week_start"]) if observations else None
    gap_monday = latest_monday + timedelta(days=7) if latest_monday else None
    target_monday = latest_monday + timedelta(days=14) if latest_monday else None

    return {
        "retrospective_notice": results["retrospective_notice"],
        "freshness": {
            "latest_obs_monday": latest_monday.isoformat() if latest_monday else None,
            "gap_week": iso_week_code(gap_monday) if gap_monday else summary["live_issue_week"],
            "gap_monday": gap_monday.isoformat() if gap_monday else None,
            "target_week": summary["live_target_week"],
            "target_monday": target_monday.isoformat() if target_monday else None,
            "publication_version": sent_meta["publication_version"],
            "retrieved_at": sent_meta["retrieved_at"],
            "model_version": model_version,
        },
        "selected_models": results["selected_models"],
        "holdout": next((f for f in results["folds"] if f["role"] == "holdout"), None),
        "validation_ablations": results.get("validation_ablations") or [],
        "observations": observations,
        "live_mlp": live_mlp,
        "holdout_mlp": holdout_mlp,
    }


def render_forecast_svg(payload: dict) -> str:
    """Build a static, prediction-first inline SVG for Île-de-France."""
    obs = payload["observations"]
    holdout_mlp = payload["holdout_mlp"]
    live = payload["live_mlp"]
    fr = payload["freshness"]
    idf_cov = (((payload.get("holdout") or {}).get("metrics") or {}).get("mlp") or {}).get("interval80_coverage_idf")

    slots: list[dict] = [
        {
            "kind": "obs",
            "label": _format_month_year(o["week_start"]),
            "inc100": o["inc100"],
            "ci_low": o["ci_low"],
            "ci_high": o["ci_high"],
            "fc": holdout_mlp.get(o["iso_week"]),
        }
        for o in obs
    ]
    slots.append({"kind": "gap", "label": _format_short_date(fr["gap_monday"])})
    if live:
        slots.append(
            {
                "kind": "live",
                "label": _format_short_date(fr["target_monday"]),
                "pred": live["pred_inc100"],
                "low80": live["low80"],
                "high80": live["high80"],
            }
        )

    W, H = 1120, 448
    pad_top, pad_right, pad_bottom, pad_left = 50, 128, 50, 60
    plot_w = W - pad_left - pad_right
    plot_h = H - pad_top - pad_bottom
    y_bottom = pad_top + plot_h

    vals = [0.0]
    for s in slots:
        if s["kind"] == "obs":
            vals.extend(v for v in (s["inc100"], s["ci_high"]) if v is not None)
            if s["fc"]:
                vals.extend(v for v in (s["fc"]["pred"], s["fc"]["high80"]) if v is not None)
        elif s["kind"] == "live":
            vals.extend(v for v in (s["pred"], s["high80"]) if v is not None)

    y_max = max(100.0, math.ceil((max(vals) * 1.07) / 50.0) * 50.0)
    n_slots = max(1, len(slots) - 1)
    step_x = plot_w / n_slots

    def x_at(i: int) -> float:
        return pad_left + (i / n_slots) * plot_w

    def y_at(v: float) -> float:
        return y_bottom - (v / y_max) * plot_h

    parts: list[str] = []
    holdout_indices = [i for i, s in enumerate(slots) if s["kind"] == "obs" and s["fc"] is not None]
    gap_idx = next((i for i, s in enumerate(slots) if s["kind"] == "gap"), None)
    live_idx = next((i for i, s in enumerate(slots) if s["kind"] == "live"), None)

    # 1. Timeline zone framing (test season + recent input tail)
    if holdout_indices:
        hx0 = x_at(holdout_indices[0]) - step_x * 0.45
        hx1 = x_at(holdout_indices[-1]) + step_x * 0.45
        cov_txt = f": {idf_cov * 100:.1f}% of actuals inside 80% range" if idf_cov is not None else ""
        parts.extend(
            [
                f'<rect x="{hx0:.1f}" y="{pad_top}" width="{hx1 - hx0:.1f}" height="{plot_h}" fill="var(--color-paper-2)"/>',
                f'<g stroke="var(--color-rule)" stroke-dasharray="3 3">'
                f'<line x1="{hx0:.1f}" x2="{hx0:.1f}" y1="{pad_top}" y2="{y_bottom}"/>'
                f'<line x1="{hx1:.1f}" x2="{hx1:.1f}" y1="{pad_top}" y2="{y_bottom}"/>'
                "</g>",
                f'<text x="{hx0 + 8:.1f}" y="{pad_top - 14}" fill="var(--color-ink)" font-size="12" font-weight="600">'
                f"2025 to 2026 test season{cov_txt}</text>",
            ]
        )
        if gap_idx is not None and holdout_indices[-1] + 1 < gap_idx:
            tail_mid = (hx1 + (x_at(gap_idx) - step_x * 0.48)) / 2.0
            parts.append(
                f'<g text-anchor="middle" fill="var(--color-muted)">'
                f'<text x="{tail_mid:.1f}" y="{pad_top - 22}" font-size="11" font-weight="600">New season input</text>'
                f'<text x="{tail_mid:.1f}" y="{pad_top - 8}" font-size="10.5">(used to train live forecast)</text>'
                "</g>"
            )

    # 2. Horizontal gridlines & Y-axis labels
    ticks = 5
    grid_lines: list[str] = []
    y_labels: list[str] = []
    for t in range(ticks + 1):
        val = (y_max / ticks) * t
        y = y_at(val)
        grid_lines.append(f'<line x1="{pad_left}" x2="{W - pad_right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        y_labels.append(f'<text x="{pad_left - 10}" y="{y + 4:.1f}">{round(val)}</text>')
    parts.append(f'<g stroke="var(--color-rule)">{"".join(grid_lines)}</g>')
    parts.append(f'<g text-anchor="end" fill="var(--color-muted)" font-size="11.5">{"".join(y_labels)}</g>')
    parts.append(
        f'<text x="16" y="{pad_top + plot_h / 2:.1f}" transform="rotate(-90 16 {pad_top + plot_h / 2:.1f})" '
        'text-anchor="middle" fill="var(--color-muted)" font-size="11.5">Doctor visits per 100,000 inhabitants</text>'
    )

    # 3. Unreported current gap week
    if gap_idx is not None:
        gx = x_at(gap_idx)
        parts.extend(
            [
                f'<rect x="{gx - step_x * 0.48:.1f}" y="{pad_top}" width="{step_x * 0.96:.1f}" height="{plot_h}" fill="var(--color-paper-3)"/>',
                f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{pad_top}" y2="{y_bottom}" stroke="var(--color-muted)" stroke-dasharray="3 3"/>',
                f'<text x="{gx:.1f}" y="{pad_top - 14}" text-anchor="middle" fill="var(--color-muted)" font-size="10.5" font-weight="600">Gap</text>',
            ]
        )

    # 4. Sentinelles survey CI band
    ci_up: list[str] = []
    ci_lo: list[str] = []
    for i, s in enumerate(slots):
        if s["kind"] == "obs" and s["ci_low"] is not None and s["ci_high"] is not None:
            ci_up.append(f"{x_at(i):.1f},{y_at(s['ci_high']):.1f}")
            ci_lo.insert(0, f"{x_at(i):.1f},{y_at(s['ci_low']):.1f}")
    if len(ci_up) > 1:
        parts.append(f'<polygon points="{" ".join(ci_up + ci_lo)}" fill="var(--color-field-soft)"/>')

    # 5. Holdout Tiny MLP 80% forecast interval ribbon + forecast line
    fc_up: list[str] = []
    fc_lo: list[str] = []
    fc_mid: list[str] = []
    for i in holdout_indices:
        fc = slots[i]["fc"]
        x = x_at(i)
        fc_mid.append(f"{x:.1f},{y_at(fc['pred']):.1f}")
        if fc["high80"] is not None and fc["low80"] is not None:
            fc_up.append(f"{x:.1f},{y_at(fc['high80']):.1f}")
            fc_lo.append(f"{x:.1f},{y_at(fc['low80']):.1f}")
    if len(fc_up) > 1:
        parts.extend(
            [
                f'<polygon points="{" ".join(fc_up + list(reversed(fc_lo)))}" fill="var(--color-mark-soft)"/>',
                f'<g fill="none" stroke="var(--color-mark-edge)" stroke-width="1.1">'
                f'<polyline points="{" ".join(fc_up)}"/>'
                f'<polyline points="{" ".join(fc_lo)}"/>'
                "</g>",
            ]
        )
    if fc_mid:
        parts.append(
            f'<polyline points="{" ".join(fc_mid)}" fill="none" stroke="var(--color-mark)" stroke-width="2.8" stroke-linejoin="miter"/>'
        )

    # 6. Observed Sentinelles incidence (line + grouped dots, stops before Gap)
    obs_coords = [(i, x_at(i), y_at(s["inc100"])) for i, s in enumerate(slots) if s["kind"] == "obs" and s["inc100"] is not None]
    if obs_coords:
        obs_pts = " ".join(f"{x:.1f},{y:.1f}" for _, x, y in obs_coords)
        parts.append(
            f'<polyline points="{obs_pts}" fill="none" stroke="var(--color-field)" stroke-width="1.65" stroke-linejoin="miter"/>'
        )
        hist_dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5"/>' for _, x, y in obs_coords[:-1])
        if hist_dots:
            parts.append(f'<g fill="var(--color-paper)" stroke="var(--color-field)" stroke-width="1.4">{hist_dots}</g>')
        last_i, lx, ly = obs_coords[-1]
        parts.extend(
            [
                f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.8" fill="var(--color-field)" stroke="var(--color-field)" stroke-width="1.4"/>',
                f'<text x="{lx - 2:.1f}" y="{ly + 20:.1f}" text-anchor="end" fill="var(--color-field)" font-size="11.5" font-weight="700">'
                f'Latest: {slots[last_i]["inc100"]:.0f}</text>',
            ]
        )

    # 7. Live forecast bar + right-margin annotations
    if live_idx is not None:
        lv = slots[live_idx]
        fx, fy = x_at(live_idx), y_at(lv["pred"])
        f_hi = y_at(lv["high80"]) if lv["high80"] is not None else fy
        f_lo = y_at(lv["low80"]) if lv["low80"] is not None else fy
        lx_lbl = fx + 15
        live_parts = [
            f'<text x="{fx + 22:.1f}" y="{pad_top - 14}" fill="var(--color-mark)" font-size="11" font-weight="700">Live</text>',
            f'<rect x="{fx - 6:.1f}" y="{f_hi:.1f}" width="12" height="{max(2.0, f_lo - f_hi):.1f}" fill="var(--color-mark-soft)" stroke="var(--color-mark)" stroke-width="1.5"/>',
            f'<line x1="{fx - 7:.1f}" x2="{fx + 7:.1f}" y1="{f_hi:.1f}" y2="{f_hi:.1f}" stroke="var(--color-mark)" stroke-width="2.2"/>',
            f'<line x1="{fx - 7:.1f}" x2="{fx + 7:.1f}" y1="{f_lo:.1f}" y2="{f_lo:.1f}" stroke="var(--color-mark)" stroke-width="2.2"/>',
            f'<rect x="{fx - 4.5:.1f}" y="{fy - 4.5:.1f}" width="9" height="9" fill="var(--color-mark)" stroke="var(--color-paper)" stroke-width="1.5"/>',
            f'<text x="{lx_lbl:.1f}" y="{fy + 1:.1f}" fill="var(--color-mark)" font-size="14" font-weight="700">{lv["pred"]:.1f}</text>',
            f'<text x="{lx_lbl:.1f}" y="{fy + 14:.1f}" fill="var(--color-mark)" font-size="10.2" font-weight="600">visits / 100k inh.</text>',
        ]
        if lv["high80"] is not None:
            live_parts.append(
                f'<text x="{lx_lbl:.1f}" y="{f_hi + 4:.1f}" fill="var(--color-mark-edge)" font-size="11" font-weight="600">{lv["high80"]:.0f} (upper 80%)</text>'
            )
        if lv["low80"] is not None:
            live_parts.append(
                f'<text x="{lx_lbl:.1f}" y="{f_lo + 4:.1f}" fill="var(--color-mark-edge)" font-size="11" font-weight="600">{lv["low80"]:.0f} (lower 80%)</text>'
            )
        parts.append("".join(live_parts))

    # 8. X-axis ticks & labels
    label_idxs = set(range(0, len(slots), 8))
    if live_idx is not None:
        label_idxs.add(live_idx)
        label_idxs = {i for i in label_idxs if i == live_idx or abs(i - live_idx) >= 5}
    x_ticks: list[str] = []
    x_labels: list[str] = []
    for i in sorted(label_idxs):
        s = slots[i]
        x = x_at(i)
        x_ticks.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y_bottom}" y2="{y_bottom + 6}"/>')
        if s["kind"] == "live":
            x_labels.append(
                f'<text x="{x:.1f}" y="{y_bottom + 23}" fill="var(--color-mark)" font-weight="700">{html.escape(s["label"])}</text>'
            )
        else:
            x_labels.append(f'<text x="{x:.1f}" y="{y_bottom + 23}">{html.escape(s["label"])}</text>')
    parts.append(f'<g stroke="var(--color-ink)">{"".join(x_ticks)}</g>')
    parts.append(f'<g text-anchor="middle" fill="var(--color-muted)" font-size="11">{"".join(x_labels)}</g>')
    parts.append(f'<line x1="{pad_left}" x2="{W - pad_right}" y1="{y_bottom}" y2="{y_bottom}" stroke="var(--color-ink)" stroke-width="1.2"/>')

    body = "\n          ".join(parts)
    return (
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" '
        'aria-label="Île-de-France respiratory doctor visit forecast and 80 percent range across the 2025 to 2026 test season, autumn 2026 input weeks, and live forecast">\n'
        f"          {body}\n"
        "        </svg>"
    )


def _render_holdout_rows(payload: dict) -> str:
    metrics = (payload.get("holdout") or {}).get("metrics") or {}
    mlp_cfg = payload["selected_models"]["mlp"]
    ridge_cfg = payload["selected_models"]["ridge"]
    pers_metrics = metrics.get("persistence") or {}
    pers_idf = pers_metrics.get("mae_idf")
    pers_all = pers_metrics.get("mae_all")

    labels = (
        ("persistence", "Repeat last week (Persistence)"),
        ("seasonal_naive", "Same week last year (Seasonal naive)"),
        ("ridge", f"Linear benchmark (Ridge, alpha {ridge_cfg['alpha']})"),
        ("mlp", f"Prespire model (Tiny MLP, alpha {mlp_cfg['alpha']})"),
    )
    rows: list[str] = []
    for key, label in labels:
        m = metrics.get(key)
        if not m:
            continue
        if key == "persistence":
            delta_txt = "baseline"
        else:
            idf_pct = f"{((m['mae_idf'] - pers_idf) / pers_idf) * 100.0:+.1f}%" if pers_idf and m.get("mae_idf") is not None else "n/a"
            all_pct = f"{((m['mae_all'] - pers_all) / pers_all) * 100.0:+.1f}%" if pers_all and m.get("mae_all") is not None else "n/a"
            delta_txt = f"{idf_pct} / {all_pct}"
        cov_idf = f"{m['interval80_coverage_idf'] * 100:.1f}%" if "interval80_coverage_idf" in m else "n/a"
        cov_all = f"{m['interval80_coverage_all'] * 100:.1f}%" if "interval80_coverage_all" in m else "n/a"
        row_cls = ' class="highlight"' if key == "mlp" else ""
        rows.append(
            f"<tr{row_cls}>"
            f"<td>{html.escape(label)}</td>"
            f'<td class="num">{_fmt(m.get("mae_idf"), 2)}</td>'
            f'<td class="num">{_fmt(m.get("mae_all"), 2)}</td>'
            f'<td class="num">{delta_txt}</td>'
            f'<td class="num">{_fmt(m.get("mae_rising"), 2)}</td>'
            f'<td class="num">{_fmt(m.get("mae_high_ge150"), 2)}</td>'
            f'<td class="num">{cov_idf} / {cov_all}</td>'
            "</tr>"
        )
    return "\n              ".join(rows)


def _render_ablation_rows(payload: dict) -> str:
    rows: list[str] = []
    for item in payload.get("validation_ablations") or []:
        m = item["models"]["mlp"]["pooled"]
        r = item["models"]["ridge"]["pooled"]
        key = item["feature_set"]
        label = FEATURE_SET_LABELS.get(key, key)
        cls = ' class="highlight"' if key == "core+weather+sos+holidays" else ""
        rows.append(
            f"<tr{cls}>"
            f"<td>{html.escape(label)}</td>"
            f'<td class="num">{_fmt(m.get("mae_idf"), 2)}</td>'
            f'<td class="num">{_fmt(m.get("mae_all"), 2)}</td>'
            f'<td class="num">{_fmt(m.get("mae_rising"), 2)}</td>'
            f'<td class="num">{_fmt(r.get("mae_all"), 2)}</td>'
            "</tr>"
        )
    return "\n              ".join(rows)


def render_html(payload: dict) -> str:
    """Render a standalone, static, plain-language dashboard for Île-de-France."""
    fr = payload["freshness"]
    obs = payload["observations"]
    latest = obs[-1] if obs else None
    live = payload["live_mlp"] or {}

    holdout_metrics = (payload.get("holdout") or {}).get("metrics") or {}
    mlp_h = holdout_metrics.get("mlp") or {}
    pers_h = holdout_metrics.get("persistence") or {}

    latest_date = _format_human_date(fr["latest_obs_monday"])
    target_date = _format_human_date(fr["target_monday"])
    retrieved_date = _format_human_date(fr["retrieved_at"][:10]) if fr.get("retrieved_at") else "n/a"

    latest_val = _fmt(latest["inc100"], 1) if latest else "n/a"
    latest_ci = (
        f"Sentinelles survey CI: {_fmt(latest['ci_low'], 0)} to {_fmt(latest['ci_high'], 0)}"
        if latest and latest["ci_low"] is not None
        else "Sentinelles survey CI unavailable"
    )
    pred_val = _fmt(live.get("pred_inc100"), 1)
    band_val = f"{_fmt(live.get('low80'), 0)} to {_fmt(live.get('high80'), 0)}" if live else "n/a"

    if latest and latest["inc100"] is not None and live.get("pred_inc100") is not None:
        diff = round(live["pred_inc100"], 1) - round(latest["inc100"], 1)
        direction = "higher" if diff >= 0 else "lower"
        delta_html = f"<strong>{abs(diff):.1f} {direction}</strong> than week of {html.escape(latest_date)}"
    else:
        delta_html = "Forecast for next complete calendar week"

    idf_mae_val = _fmt(mlp_h.get("mae_idf"), 1)
    if mlp_h.get("mae_idf") and pers_h.get("mae_idf"):
        pct = abs(((mlp_h["mae_idf"] - pers_h["mae_idf"]) / pers_h["mae_idf"]) * 100.0)
        idf_mae_sub = f"{pct:.0f}% lower error than repeating last week ({_fmt(pers_h['mae_idf'], 1)})"
    else:
        idf_mae_sub = "2025 to 2026 retrospective test"

    idf_cov = mlp_h.get("interval80_coverage_idf")
    if idf_cov is not None and idf_cov >= 0.90:
        cov_phrase = "more than 9 out of 10"
    elif idf_cov is not None:
        cov_phrase = f"{idf_cov * 100:.0f}% of"
    else:
        cov_phrase = "most"

    chart_svg = render_forecast_svg(payload)
    holdout_rows = _render_holdout_rows(payload)
    ablation_rows = _render_ablation_rows(payload)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prespire, Île-de-France Respiratory Forecast</title>
  <meta name="description" content="Weekly forecast of acute respiratory infection doctor visits per 100,000 inhabitants in Île-de-France.">
  <style>
{STYLESHEET}
  </style>
</head>
<body>
  <header class="masthead">
    <div class="container masthead-row">
      <div class="wordmark">
        <span class="wordmark-strong">Prespire</span>
        <span class="wordmark-light">Île-de-France</span>
      </div>
      <div class="masthead-meta">
        <span>Forecast for week of {html.escape(target_date)}</span>
        <span>Data retrieved {html.escape(retrieved_date)}</span>
      </div>
    </div>
  </header>

  <main>
    <section class="outlook-sheet" aria-label="Île-de-France weekly outlook">
      <div class="outlook-field-bg" aria-hidden="true"></div>
      <div class="container outlook-grid">
        <div class="outlook-left">
          <div>
            <h1 class="region-heading">Île-de-France</h1>
            <p class="outlook-summary">Expected weekly doctor visits for acute respiratory infections (IRA), forecast two weeks ahead of the latest public report.</p>
          </div>
          <div class="kpi-pair">
            <div>
              <p class="kpi-label">Last reported week ({html.escape(latest_date)})</p>
              <div class="kpi-val-line">
                <span class="kpi-val num">{latest_val}</span>
                <span class="kpi-unit">visits / 100k inhabitants</span>
              </div>
              <p class="kpi-sub num">{html.escape(latest_ci)}</p>
            </div>
            <div>
              <p class="kpi-label">Average error last winter (2025 to 2026)</p>
              <div class="kpi-val-line">
                <span class="kpi-val num">{idf_mae_val}</span>
                <span class="kpi-unit">visits / 100k inhabitants</span>
              </div>
              <p class="kpi-sub num">{html.escape(idf_mae_sub)}</p>
            </div>
          </div>
        </div>

        <div class="outlook-right">
          <div>
            <p class="kpi-label">Forecast for week of {html.escape(target_date)}</p>
            <div class="forecast-hero-line">
              <span class="forecast-hero-num num">{pred_val}</span>
              <span class="forecast-hero-unit">visits per 100,000 inhabitants</span>
            </div>
            <p class="forecast-delta num">{delta_html}</p>
          </div>
          <div class="forecast-band-row">
            <p class="kpi-label">80% forecast interval</p>
            <p class="forecast-band-val num">{band_val} visits / 100k inhabitants</p>
            <p class="kpi-sub">Sized from past out-of-sample forecast errors</p>
          </div>
        </div>
      </div>
    </section>

    <div class="notice-band" role="note">
      <div class="container">
        <p class="notice-inner"><strong>How to read these numbers:</strong> {html.escape(payload["retrospective_notice"])} Sentinelles survey bounds are <strong>empirical confidence intervals (CI)</strong> around reported visits; the red band is the model’s <strong>80% forecast interval</strong> based on past out-of-sample errors (observed coverage, not a guarantee).</p>
      </div>
    </div>

    <section class="section" aria-labelledby="chart-heading">
      <div class="container">
        <div class="section-head">
          <h2 id="chart-heading">Forecast vs. actual visits in Île-de-France</h2>
        </div>

        <div class="legend" aria-label="Chart legend">
          <span class="legend-item"><span class="swatch swatch-pred"></span>Model forecast (2 weeks ahead)</span>
          <span class="legend-item"><span class="swatch swatch-pred-band"></span>80% forecast interval</span>
          <span class="legend-item"><span class="swatch swatch-obs"></span>Actual visits (Sentinelles)</span>
          <span class="legend-item"><span class="swatch swatch-obs-band"></span>Sentinelles survey CI</span>
        </div>

        {chart_svg}

        <aside class="chart-takeaway" aria-label="Plain-language summary of the chart">
          <p><strong>Reading this chart:</strong> Over last winter (shaded left), the model predicted doctor visits two weeks in advance and {cov_phrase} actual weekly figures fell inside the red 80% range. Recent autumn weeks have no red line because they are used to prepare today’s forecast, shown by the red bar on the far right after the current unreported week.</p>
        </aside>
      </div>
    </section>

    <section class="section section--well" aria-labelledby="holdout-heading">
      <div class="container">
        <div class="section-head">
          <h2 id="holdout-heading">Accuracy over last winter (2025 to 2026 test season)</h2>
          <p class="section-note">Mean absolute error (MAE) in visits per 100,000 inhabitants across 51 test weeks. <strong>Lower is better.</strong></p>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Île-de-France MAE</th>
                <th class="num">All France MAE</th>
                <th class="num">vs Repeat last week (IDF / all)</th>
                <th class="num">Rising weeks MAE</th>
                <th class="num">High weeks (&ge;150) MAE</th>
                <th class="num">Inside 80% range (IDF / all)</th>
              </tr>
            </thead>
            <tbody>
              {holdout_rows}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="section" aria-labelledby="ablation-heading">
      <div class="container">
        <div class="section-head">
          <h2 id="ablation-heading">Why each data source is included (2023 to 2025 validation)</h2>
          <p class="section-note">Every data source was tested strictly on the 2023 to 2025 validation seasons before being evaluated on the 2025 to 2026 test season. Mean absolute error (MAE) in visits per 100,000 inhabitants. <strong>Lower is better.</strong></p>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Data sources included</th>
                <th class="num">MLP Île-de-France MAE</th>
                <th class="num">MLP all France MAE</th>
                <th class="num">MLP rising weeks MAE</th>
                <th class="num">Ridge all France MAE</th>
              </tr>
            </thead>
            <tbody>
              {ablation_rows}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <div class="container">
      Prespire {html.escape(fr["model_version"])} · Sentinelles + IQVIA (IRA, v{html.escape(fr["publication_version"])}), SurSaUD (SOS Médecins), Open-Meteo, French school holiday calendar
    </div>
  </footer>
</body>
</html>
"""


def build_dashboard(data_dir: Path, out_path: Path | None = None, history_weeks: int = DEFAULT_HISTORY_WEEKS) -> Path:
    data_dir = Path(data_dir).resolve()
    out_path = Path(out_path).resolve() if out_path else (ROOT / "dashboard.html")
    payload = load_dashboard_payload(data_dir, history_weeks=history_weeks)
    out_path.write_text(render_html(payload), encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "dashboard.html")
    parser.add_argument("--history-weeks", type=int, default=DEFAULT_HISTORY_WEEKS)
    args = parser.parse_args()
    try:
        out_path = build_dashboard(args.data_dir, args.out, history_weeks=args.history_weeks)
        print(json.dumps({"dashboard": str(out_path), "bytes": out_path.stat().st_size}, indent=2))
    except (FileNotFoundError, KeyError, ValueError, OSError, sqlite3.Error) as error:
        print(f"Dashboard build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
