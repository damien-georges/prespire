# Prespire — Acute Respiratory Infection (IRA) Forecasting for Île-de-France

Welcome to Prespire! This is a collection of models I'm building to try and forecast respiratory infections across all 13 metropolitan French regions (with Île-de-France as the primary focus), using GP consultations as the proxy metric because testing in 2026 is fairly sparse (compared to the COVID days anyway) and this highlights the incidence of serious infections.
I'm doing this because I think it's a useful (and interesting) field of research I didn't know much about, and I might use it for some future class work.

**Operating rule:** After a weekly Sentinelles release during week `W` describing observed week `W-1`, Prespire forecasts the next complete Monday–Sunday week `W+1` (`step_ahead = 2`).

> **Retrospective evaluation notice:** Historical surveillance data downloaded after consolidation include reporting revisions. Because past weekly vintages are not published retroactively, all historical backtests below are **retrospective evaluations on revised data** (using the best consolidated data available now rather than what was known at the time). Append-only release archiving (`data/sentinelles.sqlite3`) and append-only forecast archiving (`data/forecasts.sqlite3`) preserve immutable snapshots for prospective evaluation as future releases arrive.

## Quick start 

Prespire requires Python 3.10+. 

```sh
python3 -m venv .venv
source .venv/bin/activate # You don't actually have to use this one if you don't want to, but I did, so it's there. 
pip install -r requirements.txt

# 1. Reproduce features, backtests, forecast archive, and dashboard.html
python3 scripts/run_pipeline.py

# 2. Regenerate Seaborn error curves (optional)
python3 scripts/build_figures.py

# 3. Run the unit test suite (38 tests)
python3 -m unittest discover -s tests -v
```

Open [dashboard.html](dashboard.html) directly to inspect the static Île-de-France forecast outlook in a neat little dashboard! Or you could check it out on [my portfolio](https://damiengeorges.fr/prespire).

If you want to poll Sentinelles, Odissé SurSaUD (SOS Médecins), and Open-Meteo for new weekly releases before running the pipeline:

```sh
python3 scripts/run_pipeline.py --refresh
```

## Repository layout

```text
prespire/
├── dashboard.html
├── data
│   ├── features
│   ├── forecasts.sqlite3
│   ├── sentinelles.sqlite3
│   ├── sursaud.sqlite3
│   └── weather.sqlite3
├── features.py
├── figures
│   ├── mlp_architecture.svg
│   ├── mlp_error_curve.png
│   └── mlp_error_curve.svg
├── intake
│   ├── french_holidays.py
│   ├── sentinelles_intake.py
│   ├── sos_medecins_intake.py
│   └── weather_intake.py
├── model.py
├── README.md
├── requirements.txt
├── scripts
│   ├── build_figures.py
│   ├── dashboard_build.py
│   └── run_pipeline.py
└── tests
```

## Data sources & methodological safeguards

- **Target series:** Sentinelles + IQVIA combined primary-care IRA incidence (`rs_iqvia`, indicator `25`), metropolitan regions (`RDD`) and national (`PAY`), discovered from API metadata (`2020-W16` onward). Pre-2020 influenza-like-illness series are never concatenated.
- **Covariates (strictly as-of `W-1` or deterministic known-future for `W+1`):**
  - Core surveillance: regional `log1p` incidence lags (`0..4`), 1-week log difference, trailing 4- and 8-week means, national `lag0`, region one-hot encoding, and annual `sin/cos` phase for `target_week`.
  - SOS Médecins (`data/sursaud.sqlite3`): `lag0` regional `ira` and `grippe` rates plus an explicit availability indicator.
  - Regional weather (`data/weather.sqlite3`): `lag0` weekly mean temperature (°C) and absolute humidity (g/m³).
  - French school holidays (`intake/french_holidays.py`): known-future Zones A/B/C `target_week` holiday fraction and break indicators (Christmas, Winter, Toussaint, Summer).
- **Chronological splits:** Expanding-window season folds (`season_2023_2024` and `season_2024_2025` for validation; `season_2025_2026_holdout` untouched until final scoring) with strict horizon purging (`13` boundary rows removed per fold).
- **Uncertainty terminology:** Sentinelles bounds are **empirical confidence intervals (CI)** around estimated historical incidence. Model bands are **80% forecast intervals** calibrated from validation-fold `log1p` residuals; observed holdout coverage is reported empirically, **not as a guarantee**. Those bounds grow proportionally with consultation volume (since residuals are calibrated in `log1p` space), capturing the higher variance during surges.
- **Append-only forecast archive:** [model.py](model.py) writes forecasts into `data/forecasts.sqlite3` via `INSERT OR IGNORE` on `UNIQUE(fold_name, model_name, model_version, region_code, issue_week, target_week, source_release)`. Re-runs are idempotent and model upgrades (`--model-version`) coexist cleanly without overwriting prior live forecasts.

## Verified results

### Validation-only feature ablation (`2023–2025` validation folds, holdout untouched)

All feature keep/drop decisions and hyperparameter optimization were scored strictly on the two validation folds (`1,326` regional rows). Mean absolute error (MAE) in consultations per 100,000 inhabitants — **lower is better**:

| Feature set | Numeric features | Ridge MAE (all) | Ridge MAE (IDF) | Ridge MAE (rising) | Tiny MLP MAE (all) | Tiny MLP MAE (IDF) | Tiny MLP MAE (rising) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `core` | 11 | 49.08 | 37.22 | 66.10 | 48.48 | 35.79 | 68.20 |
| `core+weather` | 13 | 48.73 | 36.46 | 65.18 | 46.49 | 33.21 | 64.64 |
| `core+sos` | 14 | 47.35 | 34.99 | 62.83 | 47.38 | 33.02 | 65.97 |
| `core+weather+sos` | 16 | 46.83 | 34.04 | 61.29 | 47.43 | 33.61 | 65.67 |
| `core+holidays` | 16 | 45.25 | 30.28 | 61.14 | 44.65 | 30.41 | 60.67 |
| `core+sos+holidays` | 19 | 43.80 | 27.56 | 56.98 | 43.57 | 26.85 | 57.93 |
| **`core+weather+sos+holidays`** | **21** | **43.41** | **27.10** | **55.91** | **42.91** *(42.81 fine)* | **26.08** | **56.23** |

### Retrospective holdout benchmark (`season_2025_2026_holdout`, `663` regional rows — `v1.0` vs `v1.1`)

Mean absolute error (MAE) in consultations per 100,000 inhabitants — **lower is better**:

| Model | Version / tuning | All regions MAE | vs Persistence | Île-de-France MAE | Rising weeks MAE | High (&ge;150) MAE | Observed 80% coverage (all / IDF) | Mean 80% width |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence (`W-1`) | baseline | 48.42 | baseline | 29.33 | 53.83 | 86.99 | — | — |
| Seasonal naive (`52w` ago) | baseline | 69.40 | +43.3% | 53.80 | 54.41 | 121.16 | — | — |
| Ridge (`α = 10.0`) | `v1.0` (manual grid) | 35.54 | -26.6% | 22.09 | 38.46 | 59.62 | 77.7% / 92.2% | 125.2 |
| Ridge (`α = 28.0`) | `v1.1` (val HPO) | 35.44 | -26.8% | 21.89 | 38.24 | 59.29 | 77.2% / 90.2% | 122.7 |
| Tiny MLP (`16`, `α = 15.0`) | `v1.0` (manual grid) | 34.65 | -28.4% | 22.15 | 32.80 | 58.51 | 77.4% / 90.2% | 131.2 |
| **Tiny MLP (`16`, `α = 28.3`) — Flagship** | **`v1.1` (val HPO)** | **34.12** | **-29.5%** | **22.06** | **34.79** | **56.71** | **77.7% / 92.2%** | **124.9** |

Moving from the `v1.0` manual grid cap (`α = 15.0`) to the validation-only hyper-parameter optimum for average MAE (`α = 28.3`) lowered all-region holdout MAE (`34.65 → 34.12`), high-incidence peak MAE (`58.51 → 56.71`), and mean 80% interval width (`131.2 → 124.9`) while raising coverage (`77.4% → 77.7%` all, `90.2% → 92.2%` IDF), with a modest trade-off on rising weeks (`32.80 → 34.79`, still beating Ridge by `3.45` MAE and Persistence by `-35.4%`). Both `v1.0` and `v1.1` are archived side by side in `data/forecasts.sqlite3`.

## Flagship model: how the Tiny MLP works

While Tiny MLP and Ridge are close in Île-de-France average error (`22.06` vs `21.89`), **Tiny MLP is locked in as Prespire's flagship model** because it outperforms Ridge overall (`34.12` vs `35.44`) and gains most during **rising epidemic weeks** (`34.79` vs `38.24`) and **high-incidence peaks** (`56.71` vs `59.29`) — when healthcare pressure builds fastest — while keeping Ridge as the interpretable linear comparator.

![Prespire Tiny MLP Architecture](figures/mlp_architecture.svg)

**What the 16 hidden neurons do:** Each hidden neuron computes `h_j = tanh(w_j^T x + b_j)` over the 34 standardized and one-hot-encoded inputs, capturing bounded nonlinear interactions (such as rising SOS Médecins calls combined with cold/dry air and school-holiday timing) that a linear model cannot express, and outputs a weighted sum predicting the **2-week `log1p` shift** `Δŷ_log` added back to last week's anchor `log1p(inc100_W-1)`. Inspecting the fitted `v1.1` weights (`577` total parameters, `α = 28.3`) shows that weight decay compresses the network into **6 primary pattern detectors** (`|w_out| = 0.36–0.53`) plus **10 quieted units** (`|w_out| = 0.02–0.14`): **2 surge detectors** (`N1`, `N7`) reacting when SOS Médecins flu/IRA demand climbs ahead of GP consultations; **2 season & weather shapers** (`N14`, `N2`) blending annual `sin/cos` phase, national incidence, and absolute humidity; **2 holiday & baseline brakes** (`N15`, `N10`) encoding SurSaUD availability, 8-week mean reversion, and school breaks; and **10 softly regularized neurons** providing low-amplitude seasonal smoothing without memorizing noise.

**What `alpha` does & hyperparameter optimization:** In `MLPRegressor`, `alpha` (`α = 28.3`) controls L2 weight decay `(α / 2N) (‖W₁‖²_F + ‖w₂‖²_2)` minimized by L-BFGS. Because the network predicts the residual shift `Δŷ_log`, stronger `α` shrinks uncertain predictions smoothly back toward **Persistence** (`Δŷ = 0`) and automatically quiets redundant neurons. Hyperparameters in `v1.1` were tuned via **two-stage chronological HPO strictly on the `2023–2025` validation folds** (coarse grid over `hidden ∈ {(4,), (8,), (16,)}` × `α ∈ {1, 5, 15, 25, 40, 60}`, followed by bounded `log10(α)` optimization via `scipy.optimize.minimize_scalar`), landing at the interior validation minimum `α = 28.3` (`42.81` val MAE vs Ridge's `43.41` at `α = 28.0`). Multi-seed ensembling and direct MAE/Huber losses are planned for future iterations.

![Prespire Tiny MLP Error Curves](figures/mlp_error_curve.png)

**AI disclosure:** while design decisions were made by me, a moderately caffeinated human, Google DeepMind's *Gemini 4 Neon* model provided significant coding and documentation assistance. It's pretty good at it, too.
