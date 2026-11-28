#!/usr/bin/env python3
"""Build a compact, leak-free tabular dataset for W+1 IRA consultation forecasting.

Reads the archived SQLite databases (Sentinelles, SurSaUD/SOS Médecins, Open-Meteo
weather) in read-only mode and produces a single supervised table for the primary
operating horizon (STEP_AHEAD = 2: latest observed week W-1 -> target week W+1).
"""

import argparse
import json
import math
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from intake.french_holidays import weekly_holiday_features
from intake.sentinelles_intake import REGIONS, week_start

SORTED_REGIONS = tuple(sorted(REGIONS))
STEP_AHEAD = 2  # Latest observed week W-1 -> next complete week W+1

CORE_FEATURES = (
    # Core Sentinelles lags & recent dynamics (strictly <= latest_obs_week)
    "lag0_log1p_inc100",
    "lag1_log1p_inc100",
    "lag2_log1p_inc100",
    "lag3_log1p_inc100",
    "lag4_log1p_inc100",
    "inc_diff_1w",
    "inc_roll4_mean",
    "inc_roll8_mean",
    "lag0_log1p_nat_inc100",
    # Known-at-issue annual seasonality for target_week
    "target_sin_annual",
    "target_cos_annual",
)
SOS_FEATURES = (
    # SOS Médecins (as of latest_obs_week)
    "sursaud_available",
    "lag0_log1p_sos_ira_all",
    "lag0_log1p_sos_grippe_all",
)
WEATHER_FEATURES = (
    # Raw weekly weather (as of latest_obs_week; no harmonic detrending)
    "lag0_temp_mean_c",
    "lag0_abs_humidity_gm3",
)
HOLIDAY_FEATURES = (
    # Known-future regional French school holidays for target_week (Zones A/B/C)
    "target_school_holiday_frac",
    "target_is_christmas_break",
    "target_is_winter_break",
    "target_is_toussaint_break",
    "target_is_summer_break",
)

FEATURE_SETS = {
    "core": CORE_FEATURES,
    "core+weather": CORE_FEATURES + WEATHER_FEATURES,
    "core+sos": CORE_FEATURES + SOS_FEATURES,
    "core+weather+sos": CORE_FEATURES + SOS_FEATURES + WEATHER_FEATURES,
    "core+holidays": CORE_FEATURES + HOLIDAY_FEATURES,
    "core+sos+holidays": CORE_FEATURES + SOS_FEATURES + HOLIDAY_FEATURES,
    "core+weather+sos+holidays": CORE_FEATURES + SOS_FEATURES + WEATHER_FEATURES + HOLIDAY_FEATURES,
}

# Active default feature set (selected strictly on 2023-2025 validation folds)
NUMERIC_FEATURES = CORE_FEATURES + SOS_FEATURES + WEATHER_FEATURES + HOLIDAY_FEATURES
CATEGORICAL_FEATURES = ("region_code",)


@dataclass(frozen=True)
class ExpandingFold:
    name: str
    role: str  # "validation" or "holdout"
    train_cutoff_monday: str  # train uses target_monday <= cutoff
    eval_start_monday: str    # inclusive target_monday start
    eval_end_monday: str      # inclusive target_monday end


DEFAULT_FOLDS = (
    ExpandingFold(
        name="season_2023_2024",
        role="validation",
        train_cutoff_monday="2023-08-28",
        eval_start_monday="2023-09-04",
        eval_end_monday="2024-08-26",
    ),
    ExpandingFold(
        name="season_2024_2025",
        role="validation",
        train_cutoff_monday="2024-08-26",
        eval_start_monday="2024-09-02",
        eval_end_monday="2025-08-25",
    ),
    ExpandingFold(
        name="season_2025_2026_holdout",
        role="holdout",
        train_cutoff_monday="2025-08-25",
        eval_start_monday="2025-09-01",
        eval_end_monday="2026-08-24",
    ),
)


def iso_week_code(monday: date) -> str:
    iso = monday.isocalendar()
    return f"{iso.year}{iso.week:02d}"


def safe_log1p(val: float | None) -> float | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return math.log1p(max(0.0, float(val)))


def annual_phase(monday: date) -> tuple[float, float]:
    """Annual sin/cos phase from week midpoint, handling leap years and week 53."""
    midpoint = monday + timedelta(days=3)
    jan1 = date(midpoint.year, 1, 1)
    next_jan1 = date(midpoint.year + 1, 1, 1)
    p = (midpoint - jan1).days / (next_jan1 - jan1).days
    theta = 2.0 * math.pi * p
    return math.sin(theta), math.cos(theta)


def respiratory_season(monday: date) -> str:
    """Epidemiological respiratory season (ISO week 36 -> next year week 35)."""
    iso = monday.isocalendar()
    return f"{iso.year}-{iso.year + 1}" if iso.week >= 36 else f"{iso.year - 1}-{iso.year}"


def _open_ro(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _select_release(conn: sqlite3.Connection, source: str, as_of_utc: str | None) -> tuple[int, str, str]:
    if as_of_utc is None:
        row = conn.execute(
            "SELECT release_id, publication_version, retrieved_at "
            "FROM releases WHERE source=? ORDER BY release_id DESC LIMIT 1",
            (source,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT release_id, publication_version, retrieved_at "
            "FROM releases WHERE source=? AND retrieved_at <= ? ORDER BY release_id DESC LIMIT 1",
            (source, as_of_utc),
        ).fetchone()
    if not row:
        raise ValueError(f"No release found for source={source!r} (as_of_utc={as_of_utc!r})")
    return int(row[0]), str(row[1]), str(row[2])


def _load_sentinelles(db_path: Path, source: str, as_of_utc: str | None) -> dict:
    with closing(_open_ro(db_path)) as conn:
        rid, pub_ver, retrieved = _select_release(conn, source, as_of_utc)
        rows = conn.execute(
            "SELECT geography, region_code, iso_week, incidence_per_100k "
            "FROM observations WHERE release_id=?",
            (rid,),
        ).fetchall()
    regional: dict[tuple[str, str], float | None] = {}
    national: dict[str, float | None] = {}
    for geo, reg, iso_wk, inc in rows:
        if geo == "RDD" and reg in REGIONS:
            regional[(reg, iso_wk)] = inc
        elif geo == "PAY" and reg == "FR":
            national[iso_wk] = inc
    return {
        "meta": {"source": source, "release_id": rid, "publication_version": pub_ver, "retrieved_at": retrieved},
        "regional": regional,
        "national": national,
    }


def _load_sursaud(db_path: Path, as_of_utc: str | None) -> dict | None:
    if not db_path.exists():
        return None
    with closing(_open_ro(db_path)) as conn:
        rid, pub_ver, retrieved = _select_release(conn, "odisse_sursaud", as_of_utc)
        rows = conn.execute(
            "SELECT indicator, region_code, iso_week, sos_rate "
            "FROM sursaud_observations "
            "WHERE release_id=? AND geography='RDD' AND age_group='all' AND indicator IN ('ira', 'grippe')",
            (rid,),
        ).fetchall()
    regional: dict[tuple[str, str], dict[str, float | None]] = {}
    for ind, reg, iso_wk, sos in rows:
        if reg in REGIONS:
            regional.setdefault((reg, iso_wk), {})[f"sos_{ind}_all"] = sos
    return {
        "meta": {"release_id": rid, "publication_version": pub_ver, "retrieved_at": retrieved},
        "regional": regional,
    }


def _load_weather(db_path: Path, as_of_utc: str | None) -> dict | None:
    if not db_path.exists():
        return None
    with closing(_open_ro(db_path)) as conn:
        rid, pub_ver, retrieved = _select_release(conn, "open_meteo_regional", as_of_utc)
        rows = conn.execute(
            "SELECT region_code, iso_week, temp_mean_c, abs_humidity_gm3 "
            "FROM weather_weekly WHERE release_id=?",
            (rid,),
        ).fetchall()
    regional: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for reg, iso_wk, temp, ah in rows:
        if reg in REGIONS:
            regional[(reg, iso_wk)] = (temp, ah)
    return {
        "meta": {"release_id": rid, "publication_version": pub_ver, "retrieved_at": retrieved},
        "regional": regional,
    }


def build_panel_from_sources(
    sent_regional: dict[tuple[str, str], float | None],
    sent_national: dict[str, float | None],
    sursaud_regional: dict[tuple[str, str], dict[str, float | None]] | None = None,
    weather_regional: dict[tuple[str, str], tuple[float | None, float | None]] | None = None,
) -> pd.DataFrame:
    """Assemble a continuous Monday-grid weekly panel across the 13 regions."""
    all_mondays = sorted({week_start(wk) for (_, wk) in sent_regional})
    first_monday, last_monday = all_mondays[0], all_mondays[-1]
    grid_mondays: list[date] = []
    cur = first_monday
    while cur <= last_monday:
        grid_mondays.append(cur)
        cur += timedelta(days=7)

    rows = []
    for monday in grid_mondays:
        iso_wk = iso_week_code(monday)
        nat_inc = sent_national.get(iso_wk)
        for reg in SORTED_REGIONS:
            inc = sent_regional.get((reg, iso_wk))
            sr = (sursaud_regional or {}).get((reg, iso_wk), {})
            sos_ira = sr.get("sos_ira_all")
            sos_grippe = sr.get("sos_grippe_all")
            temp, ah = (weather_regional or {}).get((reg, iso_wk), (None, None))
            rows.append(
                {
                    "region_code": reg,
                    "iso_week": iso_wk,
                    "week_start": monday.isoformat(),
                    "inc100": inc,
                    "log1p_inc100": safe_log1p(inc),
                    "log1p_nat_inc100": safe_log1p(nat_inc),
                    "sursaud_available": 1.0 if (sos_ira is not None and sos_grippe is not None) else 0.0,
                    "log1p_sos_ira_all": safe_log1p(sos_ira),
                    "log1p_sos_grippe_all": safe_log1p(sos_grippe),
                    "temp_mean_c": temp,
                    "abs_humidity_gm3": ah,
                }
            )
    return pd.DataFrame(rows)


def build_supervised_dataset(
    panel: pd.DataFrame,
    step_ahead: int = STEP_AHEAD,
    min_history_weeks: int = 8,
    include_live_unlabelled: bool = True,
) -> pd.DataFrame:
    """Build strictly as-of W+1 supervised rows from the weekly panel."""
    records = []
    max_obs_monday = str(panel["week_start"].max())

    for reg, grp in panel.sort_values("week_start").groupby("region_code", sort=True):
        series = grp.reset_index(drop=True)
        by_monday = {row["week_start"]: row for _, row in series.iterrows()}

        for idx in range(min_history_weeks - 1, len(series)):
            cur = series.iloc[idx]
            if pd.isna(cur["inc100"]):
                continue
            hist_logs = [series.iloc[idx - lag]["log1p_inc100"] for lag in range(8)]
            if any(pd.isna(v) for v in hist_logs):
                continue

            latest_monday = date.fromisoformat(str(cur["week_start"]))
            issue_monday = latest_monday + timedelta(days=7)
            target_monday = latest_monday + timedelta(days=7 * step_ahead)
            target_str = target_monday.isoformat()
            target_row = by_monday.get(target_str)

            if target_row is None and not include_live_unlabelled:
                continue

            target_inc = None if (target_row is None or pd.isna(target_row["inc100"])) else float(target_row["inc100"])
            target_log = safe_log1p(target_inc)
            anchor_log = float(hist_logs[0])
            target_delta = None if target_log is None else (target_log - anchor_log)

            seasonal_monday = (target_monday - timedelta(days=364)).isoformat()
            seasonal_row = by_monday.get(seasonal_monday)
            seasonal_naive = (
                None
                if (seasonal_row is None or pd.isna(seasonal_row["inc100"]))
                else float(seasonal_row["inc100"])
            )

            t_sin, t_cos = annual_phase(target_monday)
            holidays = weekly_holiday_features(str(reg), target_monday)
            records.append(
                {
                    "region_code": str(reg),
                    "latest_obs_week": str(cur["iso_week"]),
                    "latest_obs_monday": str(cur["week_start"]),
                    "issue_week": iso_week_code(issue_monday),
                    "issue_monday": issue_monday.isoformat(),
                    "target_week": iso_week_code(target_monday),
                    "target_monday": target_str,
                    "step_ahead": step_ahead,
                    "target_season": respiratory_season(target_monday),
                    "is_unlabelled": 1 if target_inc is None else 0,
                    "is_current_live_forecast": 1 if (target_inc is None and str(cur["week_start"]) == max_obs_monday) else 0,
                    "anchor_inc100": float(cur["inc100"]),
                    "anchor_log1p": anchor_log,
                    "target_inc100": target_inc,
                    "target_log1p": target_log,
                    "target_delta_log1p": target_delta,
                    "persistence_pred": float(cur["inc100"]),
                    "seasonal_naive_pred": seasonal_naive,
                    # Features
                    "lag0_log1p_inc100": float(hist_logs[0]),
                    "lag1_log1p_inc100": float(hist_logs[1]),
                    "lag2_log1p_inc100": float(hist_logs[2]),
                    "lag3_log1p_inc100": float(hist_logs[3]),
                    "lag4_log1p_inc100": float(hist_logs[4]),
                    "inc_diff_1w": float(hist_logs[0] - hist_logs[1]),
                    "inc_roll4_mean": float(sum(hist_logs[:4]) / 4.0),
                    "inc_roll8_mean": float(sum(hist_logs[:8]) / 8.0),
                    "lag0_log1p_nat_inc100": None if pd.isna(cur["log1p_nat_inc100"]) else float(cur["log1p_nat_inc100"]),
                    "target_sin_annual": t_sin,
                    "target_cos_annual": t_cos,
                    "sursaud_available": float(cur["sursaud_available"]),
                    "lag0_log1p_sos_ira_all": None if pd.isna(cur["log1p_sos_ira_all"]) else float(cur["log1p_sos_ira_all"]),
                    "lag0_log1p_sos_grippe_all": None if pd.isna(cur["log1p_sos_grippe_all"]) else float(cur["log1p_sos_grippe_all"]),
                    "lag0_temp_mean_c": None if pd.isna(cur["temp_mean_c"]) else float(cur["temp_mean_c"]),
                    "lag0_abs_humidity_gm3": None if pd.isna(cur["abs_humidity_gm3"]) else float(cur["abs_humidity_gm3"]),
                    "target_school_holiday_frac": holidays["school_holiday_frac"],
                    "target_is_christmas_break": holidays["is_christmas_break"],
                    "target_is_winter_break": holidays["is_winter_break"],
                    "target_is_toussaint_break": holidays["is_toussaint_break"],
                    "target_is_summer_break": holidays["is_summer_break"],
                }
            )

    df = pd.DataFrame(records).sort_values(["latest_obs_monday", "region_code"]).reset_index(drop=True)
    return df


def split_for_fold(df: pd.DataFrame, fold: ExpandingFold) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Expanding-window split with strict horizon purging across the train cutoff."""
    labelled = df[df["is_unlabelled"] == 0]
    train = labelled[labelled["target_monday"] <= fold.train_cutoff_monday].copy()
    evaluate = labelled[
        (labelled["latest_obs_monday"] >= fold.train_cutoff_monday)
        & (labelled["target_monday"] >= fold.eval_start_monday)
        & (labelled["target_monday"] <= fold.eval_end_monday)
    ].copy()
    purged = int(
        ((labelled["latest_obs_monday"] < fold.train_cutoff_monday) & (labelled["target_monday"] > fold.train_cutoff_monday)).sum()
    )
    return train, evaluate, purged


def _write_sqlite(db_path: Path, dataset: pd.DataFrame, summary: dict) -> None:
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(db_path) + suffix)
        if sidecar.exists():
            sidecar.unlink()
    with closing(sqlite3.connect(db_path)) as conn, conn:
        dataset.to_sql("dataset", conn, index=False, if_exists="replace")
        conn.execute("CREATE TABLE feature_metadata (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
        conn.execute("INSERT INTO feature_metadata VALUES (?, ?)", ("summary", json.dumps(summary, ensure_ascii=False)))


def materialize(
    data_dir: Path,
    out_dir: Path | None = None,
    sentinelles_source: str = "rs_iqvia",
    as_of_utc: str | None = None,
) -> dict:
    data_dir = Path(data_dir).resolve()
    out_dir = Path(out_dir).resolve() if out_dir else (data_dir / "features")
    out_dir.mkdir(parents=True, exist_ok=True)

    sent = _load_sentinelles(data_dir / "sentinelles.sqlite3", source=sentinelles_source, as_of_utc=as_of_utc)
    sursaud = _load_sursaud(data_dir / "sursaud.sqlite3", as_of_utc=as_of_utc)
    weather = _load_weather(data_dir / "weather.sqlite3", as_of_utc=as_of_utc)

    panel = build_panel_from_sources(
        sent["regional"],
        sent["national"],
        sursaud["regional"] if sursaud else None,
        weather["regional"] if weather else None,
    )
    dataset = build_supervised_dataset(panel, step_ahead=STEP_AHEAD)

    fold_stats = []
    for fold in DEFAULT_FOLDS:
        tr, ev, purged = split_for_fold(dataset, fold)
        fold_stats.append(
            {
                "fold": fold.name,
                "role": fold.role,
                "train_cutoff_monday": fold.train_cutoff_monday,
                "eval_window": [fold.eval_start_monday, fold.eval_end_monday],
                "train_rows": len(tr),
                "eval_rows": len(ev),
                "purged_boundary_rows": purged,
                "eval_idf_rows": int((ev["region_code"] == "11").sum()),
            }
        )

    live = dataset[dataset["is_current_live_forecast"] == 1]
    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "as_of_utc": as_of_utc,
        "retrospective_notice": (
            "Historical observations downloaded after consolidation include revisions. "
            "Backtests prior to prospective archive start are retrospective."
        ),
        "step_ahead": STEP_AHEAD,
        "first_week": str(panel["iso_week"].min()),
        "last_week": str(panel["iso_week"].max()),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "rows_total": len(dataset),
        "rows_labelled": int((dataset["is_unlabelled"] == 0).sum()),
        "rows_live_forecast": len(live),
        "live_latest_obs_week": str(live["latest_obs_week"].iloc[0]) if len(live) else None,
        "live_issue_week": str(live["issue_week"].iloc[0]) if len(live) else None,
        "live_target_week": str(live["target_week"].iloc[0]) if len(live) else None,
        "sources": {
            "sentinelles": sent["meta"],
            "sursaud": sursaud["meta"] if sursaud else None,
            "weather": weather["meta"] if weather else None,
        },
        "expanding_folds": fold_stats,
    }

    # Remove legacy multi-horizon / CNN files if present
    for legacy in ("panel_weekly.csv", "supervised_examples.csv"):
        old = out_dir / legacy
        if old.exists():
            old.unlink()

    dataset.to_csv(out_dir / "dataset.csv", index=False)
    _write_sqlite(out_dir / "prespire_features.sqlite3", dataset, summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--as-of-utc", type=str, default=None)
    args = parser.parse_args()
    try:
        summary = materialize(args.data_dir, args.out_dir, as_of_utc=args.as_of_utc)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as error:
        print(f"Feature build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
