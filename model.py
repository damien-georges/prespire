#!/usr/bin/env python3
"""Simplest viable neural network (tiny 1-hidden-layer MLP) + linear & naive baselines
for regional W+1 acute respiratory infection (IRA) consultation forecasting.

Models compared on identical expanding-window folds (STEP_AHEAD = 2):
  1. Persistence baseline (latest observed week)
  2. Seasonal naive baseline (same week 52 weeks earlier)
  3. Ridge regression (regularised linear benchmark)
  4. Tiny MLP neural network (scikit-learn MLPRegressor, 1 hidden layer, >= 4 neurons)

All preprocessing, hyperparameter selection, and 80% empirical prediction interval
calibration are fit strictly inside earlier training/validation periods; the
2025-2026 season holdout remains untouched until final evaluation.
"""

import argparse
import json
import math
import sqlite3
import sys
import warnings
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (
    CATEGORICAL_FEATURES,
    DEFAULT_FOLDS,
    FEATURE_SETS,
    NUMERIC_FEATURES,
    materialize,
    split_for_fold,
)

MODEL_VERSION = "v1.1"
RIDGE_ALPHAS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0)
MLP_HIDDEN_GRID = ((4,), (8,), (16,))
MLP_COARSE_ALPHAS = (1.0, 5.0, 15.0, 25.0, 40.0, 60.0)


def make_pipeline(
    estimator,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> Pipeline:
    """Fold-safe tabular preprocessor + model."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                list(numeric_features),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                list(categorical_features),
            ),
        ]
    )
    return Pipeline([("prep", preprocessor), ("model", estimator)])


def make_mlp(
    hidden_layer_sizes: tuple[int, ...],
    alpha: float,
    random_state: int = 42,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> Pipeline:
    return make_pipeline(
        MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="tanh",
            solver="lbfgs",
            alpha=alpha,
            max_iter=2000,
            random_state=random_state,
        ),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )


def fit_predict_inc100(
    pipeline: Pipeline,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on 2-week log1p delta so regularisation shrinks smoothly toward persistence."""
    cols = list(numeric_features) + list(categorical_features)
    pipeline.fit(train_df[cols], train_df["target_delta_log1p"].to_numpy(dtype=float))
    pred_delta = pipeline.predict(eval_df[cols])
    pred_log = np.maximum(0.0, eval_df["anchor_log1p"].to_numpy(dtype=float) + pred_delta)
    pred_inc = np.expm1(pred_log)
    return pred_inc, pred_log


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def evaluate_predictions(eval_df: pd.DataFrame, pred_inc: np.ndarray, low80: np.ndarray | None = None, high80: np.ndarray | None = None) -> dict:
    y = eval_df["target_inc100"].to_numpy(dtype=float)
    idf_mask = (eval_df["region_code"] == "11").to_numpy()
    rising_mask = (eval_df["target_inc100"] > eval_df["anchor_inc100"]).to_numpy()
    peak_mask = (eval_df["target_inc100"] >= 150.0).to_numpy()

    out = {
        "n_rows": int(len(eval_df)),
        "mae_all": round(mae(y, pred_inc), 2),
        "mae_idf": round(mae(y[idf_mask], pred_inc[idf_mask]), 2),
        "mae_rising": round(mae(y[rising_mask], pred_inc[rising_mask]), 2),
        "mae_high_ge150": round(mae(y[peak_mask], pred_inc[peak_mask]), 2) if peak_mask.any() else None,
    }
    if low80 is not None and high80 is not None:
        covered = (y >= low80) & (y <= high80)
        out["interval80_coverage_all"] = round(float(np.mean(covered)), 3)
        out["interval80_coverage_idf"] = round(float(np.mean(covered[idf_mask])), 3)
        out["interval80_mean_width_all"] = round(float(np.mean(high80 - low80)), 2)
    return out


def _validation_mae_for_pipeline(
    df: pd.DataFrame,
    val_folds,
    pipeline_factory,
    numeric_features: Sequence[str],
) -> float:
    errs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for fold in val_folds:
            tr, ev, _ = split_for_fold(df, fold)
            pred, _ = fit_predict_inc100(pipeline_factory(), tr, ev, numeric_features=numeric_features)
            errs.append(np.abs(ev["target_inc100"].to_numpy(dtype=float) - pred))
    return float(np.mean(np.concatenate(errs)))


def _fine_tune_alpha_log10(
    coarse_alpha: float,
    coarse_mae: float,
    eval_fn,
    min_alpha: float = 0.1,
    max_alpha: float = 200.0,
) -> tuple[float, float]:
    """Bounded 1D optimization in log10(alpha) around the coarse validation winner."""
    lo = max(min_alpha, coarse_alpha / 2.0)
    hi = min(max_alpha, coarse_alpha * 2.0)
    res = minimize_scalar(
        lambda log_a: eval_fn(float(10.0**log_a)),
        bounds=(math.log10(lo), math.log10(hi)),
        method="bounded",
        options={"xatol": 0.02, "maxiter": 12},
    )
    cand_alpha = round(float(10.0**res.x), 1)
    cand_mae = eval_fn(cand_alpha)
    if cand_mae < coarse_mae:
        return cand_alpha, cand_mae
    return float(coarse_alpha), coarse_mae


def select_models_on_validation(
    df: pd.DataFrame,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    fine_tune: bool = True,
) -> tuple[float, tuple[tuple[int, ...], float]]:
    """Two-stage chronological HPO (coarse grid + bounded log10 fine search) strictly on validation folds."""
    val_folds = [f for f in DEFAULT_FOLDS if f.role == "validation"]

    def score_ridge(alpha: float) -> float:
        return _validation_mae_for_pipeline(
            df, val_folds, lambda: make_pipeline(Ridge(alpha=alpha), numeric_features=numeric_features), numeric_features
        )

    best_ridge_alpha = RIDGE_ALPHAS[0]
    best_ridge_mae = float("inf")
    for alpha in RIDGE_ALPHAS:
        score = score_ridge(alpha)
        if score < best_ridge_mae:
            best_ridge_mae = score
            best_ridge_alpha = alpha
    if fine_tune:
        best_ridge_alpha, _ = _fine_tune_alpha_log10(best_ridge_alpha, best_ridge_mae, score_ridge)

    def score_mlp(hidden: tuple[int, ...], alpha: float) -> float:
        return _validation_mae_for_pipeline(
            df, val_folds, lambda: make_mlp(hidden, alpha, numeric_features=numeric_features), numeric_features
        )

    best_mlp_hidden = MLP_HIDDEN_GRID[0]
    best_mlp_alpha = MLP_COARSE_ALPHAS[0]
    best_mlp_mae = float("inf")
    for hidden in MLP_HIDDEN_GRID:
        for alpha in MLP_COARSE_ALPHAS:
            score = score_mlp(hidden, alpha)
            if score < best_mlp_mae:
                best_mlp_mae = score
                best_mlp_hidden = hidden
                best_mlp_alpha = alpha
    if fine_tune:
        best_mlp_alpha, _ = _fine_tune_alpha_log10(
            best_mlp_alpha, best_mlp_mae, lambda a: score_mlp(best_mlp_hidden, a)
        )

    return float(best_ridge_alpha), (best_mlp_hidden, float(best_mlp_alpha))


def per_region_mae(eval_df: pd.DataFrame, pred_inc: np.ndarray) -> dict[str, float]:
    """Compute MAE per INSEE region code on an evaluation frame."""
    y = eval_df["target_inc100"].to_numpy(dtype=float)
    regions = eval_df["region_code"].to_numpy(dtype=str)
    out: dict[str, float] = {}
    for reg in sorted(set(regions)):
        mask = regions == reg
        out[reg] = round(mae(y[mask], pred_inc[mask]), 2)
    return out


def run_validation_ablations(
    df: pd.DataFrame,
    feature_sets: dict[str, Sequence[str]] | None = None,
) -> list[dict]:
    """Evaluate feature subsets strictly on the 2023-2025 validation folds (holdout untouched)."""
    feature_sets = feature_sets or FEATURE_SETS
    val_folds = [f for f in DEFAULT_FOLDS if f.role == "validation"]
    rows: list[dict] = []

    for set_name, num_feats in feature_sets.items():
        ridge_alpha, (mlp_hidden, mlp_alpha) = select_models_on_validation(
            df, numeric_features=num_feats, fine_tune=False
        )
        entry: dict = {
            "feature_set": set_name,
            "n_numeric_features": len(num_feats),
            "validation_folds": [f.name for f in val_folds],
            "selected": {
                "ridge_alpha": ridge_alpha,
                "mlp_hidden": list(mlp_hidden),
                "mlp_alpha": mlp_alpha,
            },
            "models": {},
        }
        for model_name in ("ridge", "mlp"):
            eval_frames = []
            preds = []
            by_fold = {}
            for fold in val_folds:
                tr, ev, _ = split_for_fold(df, fold)
                if model_name == "ridge":
                    pipe = make_pipeline(Ridge(alpha=ridge_alpha), numeric_features=num_feats)
                else:
                    pipe = make_mlp(mlp_hidden, mlp_alpha, numeric_features=num_feats)
                pred_inc, _ = fit_predict_inc100(pipe, tr, ev, numeric_features=num_feats)
                by_fold[fold.name] = evaluate_predictions(ev, pred_inc)
                eval_frames.append(ev)
                preds.append(pred_inc)

            pooled_ev = pd.concat(eval_frames, ignore_index=True)
            pooled_pred = np.concatenate(preds)
            pooled_metrics = evaluate_predictions(pooled_ev, pooled_pred)
            entry["models"][model_name] = {
                "pooled": pooled_metrics,
                "by_fold": by_fold,
                "per_region_mae": per_region_mae(pooled_ev, pooled_pred),
            }
        rows.append(entry)
    return rows


FORECASTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    fold_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    source_release TEXT NOT NULL,
    region_code TEXT NOT NULL,
    issue_week TEXT NOT NULL,
    latest_obs_week TEXT NOT NULL,
    target_week TEXT NOT NULL,
    step_ahead INTEGER NOT NULL,
    pred_inc100 REAL NOT NULL,
    pred_low80 REAL,
    pred_high80 REAL,
    actual_inc100 REAL,
    UNIQUE(fold_name, model_name, model_version, region_code, issue_week, target_week, source_release)
);
CREATE INDEX IF NOT EXISTS idx_forecasts_lookup
    ON forecasts (fold_name, model_version, region_code, target_week);
"""


def log_interval(pred_log: np.ndarray, q_log: float) -> tuple[np.ndarray, np.ndarray]:
    low = np.expm1(np.maximum(0.0, pred_log - q_log))
    high = np.expm1(pred_log + q_log)
    return low, high


def store_forecasts(db_path: Path, rows: list[tuple]) -> int:
    """Append forecast rows into dedicated forecasts.sqlite3 without overwriting history."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, timeout=10)) as conn, conn:
        conn.executescript(FORECASTS_SCHEMA)
        before = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
        conn.executemany(
            """
            INSERT OR IGNORE INTO forecasts (
                created_at, fold_name, model_name, model_version, source_release,
                region_code, issue_week, latest_obs_week, target_week, step_ahead,
                pred_inc100, pred_low80, pred_high80, actual_inc100
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        after = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
    return int(after - before)


def _source_release_id(feat_dir: Path) -> str:
    summary_path = feat_dir / "summary.json"
    if not summary_path.exists():
        return "unknown"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sent = summary.get("sources", {}).get("sentinelles") or {}
    source = sent.get("source", "unknown")
    pub_ver = sent.get("publication_version", "unknown")
    return f"{source}:{pub_ver}"


def run_experiment(
    data_dir: Path,
    rebuild_features: bool = False,
    model_version: str = MODEL_VERSION,
    include_ablations: bool = True,
) -> dict:
    data_dir = Path(data_dir).resolve()
    feat_dir = data_dir / "features"
    csv_path = feat_dir / "dataset.csv"
    if rebuild_features or not csv_path.exists():
        materialize(data_dir, feat_dir)

    df = pd.read_csv(csv_path, dtype={"region_code": str, "latest_obs_week": str, "issue_week": str, "target_week": str})
    source_release = _source_release_id(feat_dir)

    ablations = run_validation_ablations(df) if include_ablations else None
    best_ridge_alpha, (best_mlp_hidden, best_mlp_alpha) = select_models_on_validation(df)

    # First pass on validation folds to get out-of-sample log residuals for 80% forecast intervals
    val_log_residuals: dict[str, list[np.ndarray]] = {"ridge": [], "mlp": []}
    fold_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for fold in DEFAULT_FOLDS:
        tr, ev, _ = split_for_fold(df, fold)
        r_inc, r_log = fit_predict_inc100(make_pipeline(Ridge(alpha=best_ridge_alpha)), tr, ev)
        m_inc, m_log = fit_predict_inc100(make_mlp(best_mlp_hidden, best_mlp_alpha), tr, ev)
        fold_preds[fold.name] = {"ridge": (r_inc, r_log), "mlp": (m_inc, m_log)}
        if fold.role == "validation":
            y_log = ev["target_log1p"].to_numpy(dtype=float)
            val_log_residuals["ridge"].append(np.abs(y_log - r_log))
            val_log_residuals["mlp"].append(np.abs(y_log - m_log))

    # Empirical 80% log-residual half-width calibrated strictly on validation folds
    q80_log = {
        name: float(np.quantile(np.concatenate(res), 0.80))
        for name, res in val_log_residuals.items()
    }

    now_utc = datetime.now(timezone.utc).isoformat()
    forecast_rows: list[tuple] = []
    fold_reports = []

    for fold in DEFAULT_FOLDS:
        _, ev, purged = split_for_fold(df, fold)
        pers = ev["persistence_pred"].to_numpy(dtype=float)
        seas = ev["seasonal_naive_pred"].to_numpy(dtype=float)
        r_inc, r_log = fold_preds[fold.name]["ridge"]
        m_inc, m_log = fold_preds[fold.name]["mlp"]

        # Only attach calibrated 80% forecast intervals to holdout (since q80 was fit on validation folds)
        r_low, r_high = log_interval(r_log, q80_log["ridge"]) if fold.role == "holdout" else (None, None)
        m_low, m_high = log_interval(m_log, q80_log["mlp"]) if fold.role == "holdout" else (None, None)

        metrics = {
            "persistence": evaluate_predictions(ev, pers),
            "seasonal_naive": evaluate_predictions(ev, seas),
            "ridge": evaluate_predictions(ev, r_inc, r_low, r_high),
            "mlp": evaluate_predictions(ev, m_inc, m_low, m_high),
        }
        fold_entry = {
            "fold": fold.name,
            "role": fold.role,
            "purged_boundary_rows": purged,
            "metrics": metrics,
        }
        if fold.role == "holdout":
            fold_entry["per_region_mae"] = {
                "persistence": per_region_mae(ev, pers),
                "seasonal_naive": per_region_mae(ev, seas),
                "ridge": per_region_mae(ev, r_inc),
                "mlp": per_region_mae(ev, m_inc),
            }
        fold_reports.append(fold_entry)

        # Archive holdout predictions into append-only forecasts.sqlite3
        if fold.role == "holdout":
            for model_name, preds, lows, highs in (
                ("persistence", pers, None, None),
                ("seasonal_naive", seas, None, None),
                ("ridge", r_inc, r_low, r_high),
                ("mlp", m_inc, m_low, m_high),
            ):
                for i, row in enumerate(ev.itertuples(index=False)):
                    if np.isnan(preds[i]):
                        continue
                    forecast_rows.append(
                        (
                            now_utc,
                            fold.name,
                            model_name,
                            model_version,
                            source_release,
                            row.region_code,
                            row.issue_week,
                            row.latest_obs_week,
                            row.target_week,
                            int(row.step_ahead),
                            float(preds[i]),
                            None if lows is None else float(lows[i]),
                            None if highs is None else float(highs[i]),
                            float(row.target_inc100),
                        )
                    )

    # Live W+1 forecast trained on all available labelled history
    labelled = df[df["is_unlabelled"] == 0]
    live = df[df["is_current_live_forecast"] == 1].copy()
    live_forecasts = []
    if len(live):
        mlp_inc, mlp_log = fit_predict_inc100(make_mlp(best_mlp_hidden, best_mlp_alpha), labelled, live)
        mlp_low, mlp_high = log_interval(mlp_log, q80_log["mlp"])
        ridge_inc, ridge_log = fit_predict_inc100(make_pipeline(Ridge(alpha=best_ridge_alpha)), labelled, live)
        ridge_low, ridge_high = log_interval(ridge_log, q80_log["ridge"])

        for i, row in enumerate(live.itertuples(index=False)):
            live_forecasts.append(
                {
                    "region_code": row.region_code,
                    "issue_week": row.issue_week,
                    "latest_obs_week": row.latest_obs_week,
                    "target_week": row.target_week,
                    "latest_inc100": round(float(row.anchor_inc100), 1),
                    "mlp_pred_inc100": round(float(mlp_inc[i]), 1),
                    "mlp_low80": round(float(mlp_low[i]), 1),
                    "mlp_high80": round(float(mlp_high[i]), 1),
                    "ridge_pred_inc100": round(float(ridge_inc[i]), 1),
                    "ridge_low80": round(float(ridge_low[i]), 1),
                    "ridge_high80": round(float(ridge_high[i]), 1),
                }
            )
            for model_name, p, lo, hi in (
                ("mlp", mlp_inc[i], mlp_low[i], mlp_high[i]),
                ("ridge", ridge_inc[i], ridge_low[i], ridge_high[i]),
            ):
                forecast_rows.append(
                    (
                        now_utc,
                        "live",
                        model_name,
                        model_version,
                        source_release,
                        row.region_code,
                        row.issue_week,
                        row.latest_obs_week,
                        row.target_week,
                        int(row.step_ahead),
                        float(p),
                        float(lo),
                        float(hi),
                        None,
                    )
                )

    forecasts_db = data_dir / "forecasts.sqlite3"
    inserted_rows = store_forecasts(forecasts_db, forecast_rows)

    report = {
        "created_at": now_utc,
        "model_version": model_version,
        "source_release": source_release,
        "forecasts_db": str(forecasts_db),
        "forecasts_inserted": inserted_rows,
        "retrospective_notice": (
            "Historical Sentinelles data include revisions; backtests below are "
            "retrospective evaluations on revised data."
        ),
        "active_numeric_features": list(NUMERIC_FEATURES),
        "selected_models": {
            "ridge": {"alpha": best_ridge_alpha},
            "mlp": {
                "hidden_layer_sizes": list(best_mlp_hidden),
                "hidden_neurons": int(sum(best_mlp_hidden)),
                "activation": "tanh",
                "solver": "lbfgs",
                "alpha": best_mlp_alpha,
            },
        },
        "calibration_q80_log_from_validation": {k: round(v, 4) for k, v in q80_log.items()},
        "validation_ablations": ablations,
        "folds": fold_reports,
        "live_forecast_idf": next((r for r in live_forecasts if r["region_code"] == "11"), None),
        "live_forecasts_all_regions": live_forecasts,
    }
    (feat_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--rebuild-features", action="store_true")
    parser.add_argument("--model-version", type=str, default=MODEL_VERSION)
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()
    try:
        report = run_experiment(
            args.data_dir,
            rebuild_features=args.rebuild_features,
            model_version=args.model_version,
            include_ablations=not args.skip_ablations,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        print(f"Modelling failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
