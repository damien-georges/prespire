#!/usr/bin/env python3
"""Single reproducible entry point for Prespire.

Default mode runs 100% offline against archived SQLite snapshots in data/:
  1. features.materialize()        -> data/features/dataset.csv, summary.json, prespire_features.sqlite3
  2. model.run_experiment()        -> data/features/results.json + append-only data/forecasts.sqlite3
  3. dashboard_build.build_dashboard() -> dashboard.html

Pass --refresh to fetch new weekly releases from Sentinelles, SurSaUD, and Open-Meteo first.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import features
import model
from scripts import dashboard_build


def run_pipeline(
    data_dir: Path,
    dashboard_out: Path | None = None,
    refresh: bool = False,
    model_version: str = model.MODEL_VERSION,
    include_ablations: bool = True,
) -> dict:
    data_dir = Path(data_dir).resolve()
    intake_results = None

    if refresh:
        from intake import sentinelles_intake, sos_medecins_intake, weather_intake

        intake_results = {
            "sentinelles": sentinelles_intake.ingest(data_dir),
            "sursaud": sos_medecins_intake.ingest(data_dir),
            "weather": weather_intake.ingest(data_dir),
        }

    feat_summary = features.materialize(data_dir)
    model_report = model.run_experiment(
        data_dir,
        rebuild_features=False,
        model_version=model_version,
        include_ablations=include_ablations,
    )
    dash_path = dashboard_build.build_dashboard(data_dir, out_path=dashboard_out)

    holdout = next((f for f in model_report["folds"] if f["role"] == "holdout"), None)
    return {
        "mode": "refresh+offline" if refresh else "offline",
        "intake": intake_results,
        "features": {
            "rows_total": feat_summary["rows_total"],
            "live_target_week": feat_summary["live_target_week"],
            "source_release": model_report["source_release"],
        },
        "model": {
            "model_version": model_report["model_version"],
            "forecasts_inserted": model_report["forecasts_inserted"],
            "holdout_mae_all": {k: v["mae_all"] for k, v in (holdout["metrics"].items() if holdout else ())},
            "live_forecast_idf": model_report["live_forecast_idf"],
        },
        "dashboard": str(dash_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--dashboard-out", type=Path, default=ROOT / "dashboard.html")
    parser.add_argument("--refresh", action="store_true", help="Fetch live API updates before running offline pipeline")
    parser.add_argument("--model-version", type=str, default=model.MODEL_VERSION)
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()
    try:
        summary = run_pipeline(
            args.data_dir,
            dashboard_out=args.dashboard_out,
            refresh=args.refresh,
            model_version=args.model_version,
            include_ablations=not args.skip_ablations,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (FileNotFoundError, ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f"Pipeline failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
