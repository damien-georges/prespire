#!/usr/bin/env python3
"""Generate publication-ready Seaborn error curves for the Prespire Tiny MLP.

Outputs:
  - figures/mlp_error_curve.png (220 DPI raster for reports & README)
  - figures/mlp_error_curve.svg (vector version)

Panel A: Validation-only MAE vs L2 regularization alpha across hidden widths (4, 8, 16)
         strictly on the 2023-2025 validation folds (holdout untouched).
Panel B: Weekly retrospective holdout absolute error trajectory (2025-2026 season)
         comparing Tiny MLP, Ridge, and Persistence, with rising epidemic weeks shaded.
"""

import argparse
import json
import sqlite3
import sys
import warnings
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge

from features import DEFAULT_FOLDS, split_for_fold
from model import fit_predict_inc100, make_mlp, make_pipeline

BASE_ALPHA_SWEEP = (0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 35.0, 50.0, 100.0)


def compute_validation_regularization_curve(
    df: pd.DataFrame,
    hidden: tuple[int, ...],
    selected_mlp_alpha: float,
    selected_ridge_alpha: float,
) -> tuple[pd.DataFrame, float, float]:
    """Evaluate flagship MLP validation MAE across alpha strictly on 2023-2025 folds."""
    val_folds = [f for f in DEFAULT_FOLDS if f.role == "validation"]
    alphas = sorted({*BASE_ALPHA_SWEEP, float(selected_mlp_alpha)})
    records = []

    pers_errs = []
    for fold in val_folds:
        _, ev, _ = split_for_fold(df, fold)
        pers_errs.append(np.abs(ev["target_inc100"].to_numpy(dtype=float) - ev["persistence_pred"].to_numpy(dtype=float)))
    pers_val_mae = float(np.mean(np.concatenate(pers_errs)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for alpha in alphas:
            errs = []
            for fold in val_folds:
                tr, ev, _ = split_for_fold(df, fold)
                pred, _ = fit_predict_inc100(make_mlp(hidden, alpha), tr, ev)
                errs.append(np.abs(ev["target_inc100"].to_numpy(dtype=float) - pred))
            records.append(
                {
                    "alpha": alpha,
                    "val_mae": float(np.mean(np.concatenate(errs))),
                }
            )

    ridge_errs = []
    for fold in val_folds:
        tr, ev, _ = split_for_fold(df, fold)
        pred, _ = fit_predict_inc100(make_pipeline(Ridge(alpha=selected_ridge_alpha)), tr, ev)
        ridge_errs.append(np.abs(ev["target_inc100"].to_numpy(dtype=float) - pred))
    ridge_val_mae = float(np.mean(np.concatenate(ridge_errs)))

    return pd.DataFrame(records), ridge_val_mae, pers_val_mae


def load_holdout_weekly_errors(
    data_dir: Path,
    df: pd.DataFrame,
    model_version: str,
    mlp_label: str,
    ridge_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load archived holdout predictions for model_version from data/forecasts.sqlite3."""
    fc_db = data_dir / "forecasts.sqlite3"
    with closing(sqlite3.connect(fc_db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        fc = pd.read_sql_query(
            """
            SELECT model_name, region_code, target_week, pred_inc100, actual_inc100
            FROM forecasts
            WHERE fold_name = 'season_2025_2026_holdout'
              AND model_version = ?
              AND model_name IN ('persistence', 'ridge', 'mlp')
            """,
            conn,
            params=(model_version,),
        )

    week_meta = (
        df[df["is_unlabelled"] == 0][["region_code", "target_week", "target_monday", "anchor_inc100", "target_inc100"]]
        .drop_duplicates(subset=["region_code", "target_week"])
    )
    merged = fc.merge(week_meta, on=["region_code", "target_week"], how="left")
    merged["target_date"] = pd.to_datetime(merged["target_monday"])
    merged["abs_error"] = (merged["actual_inc100"] - merged["pred_inc100"]).abs()

    label_map = {
        "mlp": mlp_label,
        "ridge": ridge_label,
        "persistence": "Persistence (W-1)",
    }
    merged["Model"] = merged["model_name"].map(label_map)

    week_rising = (
        merged[merged["model_name"] == "mlp"]
        .assign(is_rising=lambda x: x["target_inc100"] > x["anchor_inc100"])
        .groupby("target_date", as_index=False)
        .agg(frac_rising=("is_rising", "mean"), mean_inc=("target_inc100", "mean"))
    )
    return merged, week_rising


def build_error_curves(data_dir: Path, out_dir: Path) -> list[Path]:
    data_dir = Path(data_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = json.loads((data_dir / "features" / "results.json").read_text(encoding="utf-8"))
    model_version = results.get("model_version", "v1.1")
    mlp_cfg = results["selected_models"]["mlp"]
    ridge_alpha = float(results["selected_models"]["ridge"]["alpha"])
    mlp_alpha = float(mlp_cfg["alpha"])
    mlp_hidden = tuple(mlp_cfg["hidden_layer_sizes"])
    holdout_m = next(f["metrics"] for f in results["folds"] if f["role"] == "holdout")

    mlp_label = f"Tiny MLP ({sum(mlp_hidden)}, α={mlp_alpha:g})"
    ridge_label = f"Ridge (α={ridge_alpha:g})"

    df = pd.read_csv(
        data_dir / "features" / "dataset.csv",
        dtype={"region_code": str, "latest_obs_week": str, "issue_week": str, "target_week": str},
    )
    reg_curve, ridge_val_mae, pers_val_mae = compute_validation_regularization_curve(
        df, mlp_hidden, mlp_alpha, ridge_alpha
    )
    holdout_err, week_rising = load_holdout_weekly_errors(data_dir, df, model_version, mlp_label, ridge_label)

    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#f7f6f2",
            "grid.color": "#e8e5dc",
            "grid.linewidth": 0.8,
            "axes.edgecolor": "#c7c2b6",
            "axes.labelcolor": "#17191d",
            "xtick.color": "#4e5563",
            "ytick.color": "#4e5563",
            "text.color": "#17191d",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        },
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.subplots_adjust(wspace=0.22, top=0.83, bottom=0.16, left=0.06, right=0.98)

    # ---- Panel A: Validation MAE vs alpha (Flagship 16-neuron MLP) ----
    sns.lineplot(
        data=reg_curve,
        x="alpha",
        y="val_mae",
        color="#c44d28",
        marker="o",
        linewidth=2.4,
        markersize=7.0,
        label=f"Tiny MLP ({sum(mlp_hidden)} neurons)",
        ax=ax1,
    )
    ax1.set_xscale("log")
    ax1.axhline(ridge_val_mae, color="#2e5678", linestyle="--", linewidth=1.6, label=f"{ridge_label}: {ridge_val_mae:.2f}")
    ax1.axhline(pers_val_mae, color="#8c929c", linestyle=":", linewidth=1.6, label=f"Persistence: {pers_val_mae:.2f}")

    # Highlight HPO-selected interior optimum
    sel = reg_curve[reg_curve["alpha"] == mlp_alpha].iloc[0]
    ax1.scatter([sel["alpha"]], [sel["val_mae"]], s=140, color="#c44d28", edgecolor="#ffffff", linewidth=2.0, zorder=6)
    ax1.annotate(
        f"HPO optimum ({model_version})\nα = {mlp_alpha:g} → {sel['val_mae']:.2f}",
        xy=(sel["alpha"], sel["val_mae"]),
        xytext=(2.3, 40.0),
        fontsize=9.2,
        fontweight="bold",
        color="#c44d28",
        arrowprops={"arrowstyle": "->", "color": "#c44d28", "lw": 1.3},
    )

    ax1.set_title("A. Validation MAE vs. weight decay α (2023–2025 folds)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.set_xlabel("L2 weight decay α (log scale)", fontsize=10)
    ax1.set_ylabel("Mean absolute error (consultations / 100k)", fontsize=10)
    ax1.set_ylim(38.8, 64.0)
    ax1.legend(title="", frameon=True, facecolor="#ffffff", edgecolor="#dfdcd3", fontsize=8.6, loc="upper right")
    sns.despine(ax=ax1, top=True, right=True)

    # ---- Panel B: Retrospective Holdout Weekly MAE Trajectory (2025-2026) ----
    rising_dates = week_rising[week_rising["frac_rising"] >= 0.6]["target_date"].tolist()
    shaded_legend_added = False
    for dt in rising_dates:
        ax2.axvspan(
            dt - pd.Timedelta(days=3.5),
            dt + pd.Timedelta(days=3.5),
            color="#f6dccf",
            alpha=0.55,
            zorder=0,
            label="Rising weeks (≥60% regions up)" if not shaded_legend_added else None,
        )
        shaded_legend_added = True

    model_palette = {
        mlp_label: "#c44d28",
        ridge_label: "#2e5678",
        "Persistence (W-1)": "#8c929c",
    }
    weekly_mean = holdout_err.groupby(["target_date", "Model"], as_index=False)["abs_error"].mean()
    sns.lineplot(
        data=weekly_mean,
        x="target_date",
        y="abs_error",
        hue="Model",
        hue_order=[mlp_label, ridge_label, "Persistence (W-1)"],
        style="Model",
        style_order=[mlp_label, ridge_label, "Persistence (W-1)"],
        palette=model_palette,
        dashes={mlp_label: "", ridge_label: (4, 2), "Persistence (W-1)": (1.5, 1.5)},
        linewidth=2.1,
        ax=ax2,
    )

    ax2.set_title("B. Weekly holdout error across 2025–2026 season (13-region mean)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.set_xlabel("Target week (2025–2026 retrospective holdout)", fontsize=10)
    ax2.set_ylabel("Weekly mean absolute error (/ 100k)", fontsize=10)
    ax2.set_ylim(0, 192)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.legend(title="", frameon=True, facecolor="#ffffff", edgecolor="#dfdcd3", fontsize=8.6, loc="upper right")

    ax2.text(
        0.98,
        0.66,
        f"Holdout MAE (663 rows, {model_version})\n"
        f"• All weeks:   MLP {holdout_m['mlp']['mae_all']:.2f} | Ridge {holdout_m['ridge']['mae_all']:.2f} | Pers. {holdout_m['persistence']['mae_all']:.2f}\n"
        f"• Rising:       MLP {holdout_m['mlp']['mae_rising']:.2f} | Ridge {holdout_m['ridge']['mae_rising']:.2f} | Pers. {holdout_m['persistence']['mae_rising']:.2f}\n"
        f"• High ≥150: MLP {holdout_m['mlp']['mae_high_ge150']:.2f} | Ridge {holdout_m['ridge']['mae_high_ge150']:.2f} | Pers. {holdout_m['persistence']['mae_high_ge150']:.2f}",
        transform=ax2.transAxes,
        va="top",
        ha="right",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.48", "facecolor": "#ffffff", "edgecolor": "#dfdcd3", "alpha": 0.96},
    )
    sns.despine(ax=ax2, top=True, right=True)

    fig.suptitle(
        "Prespire Tiny MLP Error Curves — Validation HPO & Holdout Performance",
        fontsize=14,
        fontweight="bold",
        x=0.06,
        ha="left",
        y=0.95,
    )
    fig.text(
        0.06,
        0.025,
        "Note: Panel A tunes weight decay α strictly on 2023–2025 validation folds (holdout untouched). Panel B is a retrospective backtest on revised Sentinelles data (2025–2026 holdout).",
        fontsize=8.6,
        color="#6e7582",
    )

    out_png = out_dir / "mlp_error_curve.png"
    out_svg = out_dir / "mlp_error_curve.svg"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)
    return [out_png, out_svg]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    paths = build_error_curves(args.data_dir, args.out_dir)
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
