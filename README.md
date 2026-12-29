# Spotter Freight Rate Prediction Pipeline

A reproducible, leak-free machine learning solution for predicting truckload freight rates (`posted_rate`) on strictly future lanes and generating a 31-day fixed-input December 2025 forecast.

- **Walkthrough Video:** https://youtu.be/UU2dlkTIlOk
- **Ownership:** Independent machine learning project by [Shahid Hasan Shovu](https://github.com/mrshanshuvo).
- **CI:** GitHub Actions (`.github/workflows/ci.yml`) syntax-checks all Python scripts and validates committed prediction CSV schemas/bounds and CV artifacts without requiring private datasets.

## Overview & Assessment Objective

- **Goal:** Train and validate on historical loads (`Jan–Oct 2025`), predict `posted_rate` for **12,000 future loads** (`Nov–Dec 2025`), and produce a daily forecast for a fixed lane (`Lexington → Fort Wayne`, `360 mi`, `Dry Van`, `32,000 lb`) across `2025-12-01` to `2025-12-31`.
- **Selected Model:** `LGBM_L1_withMI` (LightGBM with L1 / MAE loss on rate-per-mile `rpm = posted_rate / distance`, reconstructed as `pred_rpm * distance`).
- **Key Result:** Mean expanding-window chronological CV `RAW MAE = $111.45` (**26.4% lower** than the `$151.34` `Ridge_noMI` baseline), `RAW MAPE = 4.81%`, and `CORE R² = 0.9959`.

## Dataset Description

The original supplied datasets and assessment PDF are **excluded from this repository** via `.gitignore` to avoid redistributing assessment materials. Reviewers reproducing the full pipeline should place the original files locally:

- `data/train_test.csv` — 48,000 labeled rows (`2025-01-01` → `2025-10-31`, 64 cities, 4,014 lanes)
- `data/validation.csv` — 12,000 unlabeled rows (`2025-11-01` → `2025-12-31`, 72 cities including 8 unseen, 1,461 unseen-lane rows)
- `data/validation_predictions_template.csv` — 12,000 `load_id` rows (`TE-000001`–`TE-012000`)
- `data/december_chart_inputs.csv` — 31 fixed-input rows for December 2025 (no `market_index`, `quote_signal`, or coordinates)
- `score.py` — Official Spotter output validator & chart generator

## Technical Stack

- **Language:** Python 3.12
- **Core / Scorer:** `numpy`, `pandas`, `matplotlib` ([requirements.txt](requirements.txt))
- **Modeling:** `scikit-learn==1.10.0`, `lightgbm==4.7.0`, `scipy==1.18.1` ([requirements-modeling.txt](requirements-modeling.txt))

## Data-Quality Findings & Cleaning

| Issue | Observed Evidence | Treatment |
|---|---|---|
| **`quote_signal` trap** | Monthly `corr(quote_signal, rpm)` flips between `+0.45..+0.49` (Jan/Feb/Mar/Jun/Sep), `-0.43..-0.47` (Apr/May/Jul/Oct), and `-0.014` (Aug); missing from December inputs | Dropped completely |
| **Negative weights** | 292 train (`0.61%`) and 145 val (`1.21%`) rows `< 0`; matched against positive-weight loads, pricing aligns with `abs(weight)` (`corr = +0.333` with normalized `rpm`) | Applied `abs(weight)` |
| **Missing values** | `weight`: 300 train / 165 val; `market_index`: 374 train / 249 val | Imputed strictly inside each training fold (equipment median for `weight`; global median for `market_index`) |
| **8 unseen cities in val** | 1,447 val rows (`12.1%`) involve unseen pickup/delivery cities (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) | Coordinate-based spatial features instead of memorized city IDs |
| **Two-sided extreme outliers** | ~1.4% of train rows fall outside `rpm ∈ [$1.00, $4.00/mi]` (range `$0.33–$14.13/mi`), inflating holdout `RAW RMSE` ~5–6× vs `CORE RMSE` | Retained all rows in validation; trained with robust L1 loss |
| **Temporal shift** | `validation.csv` is strictly in the future; `market_index` declines from May peak (`1.30`) to Sep–Dec (`0.89–0.96`) | Expanding-window chronological validation |

## Feature Engineering

- **Distance:** `distance`, `log_distance`, `inv_distance` (`1 / distance`)
- **Weight & equipment:** `abs_weight` (imputed by equipment median), one-hot `equipment` (`Dry Van`, `Flatbed`, `Reefer`)
- **Calendar:** cyclical `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`, plus `is_weekend`
- **Spatial:** `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `delta_lat`, `delta_lon`, `haversine_miles`, `bearing_sin`, `bearing_cos` (training-set lookup used for December inputs)
- **Market signal:** `market_index` (in `withMI` models only)
- **Target scaling:** predict `rpm = posted_rate / distance`, then reconstruct `predicted_rate = clip(pred_rpm, 0.1, ∞) * distance`

## Validation Strategy & Model Selection

All 14 candidate variants were evaluated on **3 expanding-window chronological splits** (no random K-Fold):

1. `Jul_2025`: Train `Jan–Jun 2025` → Validate `Jul 2025` (`4,912` rows)
2. `Aug_2025`: Train `Jan–Jul 2025` → Validate `Aug 2025` (`4,759` rows)
3. `SepOct_2025`: Train `Jan–Aug 2025` → Validate `Sep–Oct 2025` (`9,523` rows; 2-month horizon matching `Nov–Dec`)

### Mean Forward CV Results (Top & Reference Models)

| Rank | Model | MI | Trim | RAW MAE | RAW RMSE | RAW MAPE | RAW R² | CORE MAE | CORE RMSE | CORE R² |
|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`LGBM_L1_withMI`** | Yes | No | **$111.45** | **$626.79** | **4.81%** | **0.8258** | **$58.36** | **$83.45** | **0.9959** |
| 2 | `LGBM_L2_trim_withMI` | Yes | Yes | $112.03 | $627.06 | 4.84% | 0.8257 | $58.94 | $83.78 | 0.9959 |
| 3 | `HGB_L2_trim_withMI` | Yes | Yes | $112.07 | $627.11 | 4.84% | 0.8257 | $58.97 | $84.22 | 0.9958 |
| 4 | `HGB_L1_withMI` | Yes | No | $112.31 | $626.97 | 4.86% | 0.8257 | $59.23 | $84.30 | 0.9959 |
| 5 | `HGB_L1_noMI` | No | No | $117.53 | $627.10 | 5.05% | 0.8257 | $64.54 | $91.33 | 0.9950 |
| 8 | `LGBM_L1_noMI` | No | No | $118.96 | $627.14 | 5.12% | 0.8256 | $66.02 | $92.84 | 0.9947 |
| 9 | `Ridge_withMI` | Yes | No | $137.42 | $630.20 | 5.97% | 0.8239 | $84.72 | $118.45 | 0.9920 |
| 11 | `Ridge_noMI` (baseline) | No | No | $151.34 | $633.11 | 6.54% | 0.8223 | $98.85 | $135.88 | 0.9898 |
| 13 | `LGBM_L2_withMI` | Yes | No | $160.54 | $643.53 | 6.90% | 0.8163 | $108.08 | $169.02 | 0.9832 |

Full leaderboard: [artifacts/cv_summary.csv](artifacts/cv_summary.csv) and [artifacts/cv_results.csv](artifacts/cv_results.csv).

![Model Comparison](artifacts/model_comparison.png)

## December 2025 Fixed-Input Forecast

`data/december_chart_inputs.csv` omits `market_index`, `quote_signal`, and coordinates. To avoid any cross-file leakage, we did **not** copy `market_index` from `validation.csv`. Instead, we trained a companion same-architecture model without `market_index` (`lgbm_l1_noMI_for_dec`) and looked up training coordinates for Lexington and Fort Wayne.

![December 2025 Predicted Load Rate](scorer_results/candidate_december.png)

## Setup & Execution

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt -r requirements-modeling.txt

# 1. Run chronological CV and generate predictions (requires supplied CSVs in data/)
python src/train_predict.py

# 2. Validate outputs and create the December chart (requires supplied score.py)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_predictions.csv

# 3. Regenerate the 4-page PDF report
python src/build_report.py
```

## Outputs & Deliverables

| File | Description |
|---|---|
| `validation_predictions.csv` | 12,000 rows (`load_id,predicted_rate`), validated by `score.py` (`$180.33–$6,610.01`, median `$1,940.26`) |
| `data/december_chart_predictions.csv` | 31 fixed-input rows for Dec 2025 (`$776.07–$795.76`, mean `$786.60`) |
| `scorer_results/candidate_december.png` | Official December prediction chart generated by `score.py` |
| `Spotter_Freight_Rate_ML_Report.pdf` | 4-page summary report covering EDA, validation, model comparison, and forecast |
| `LOOM_SCRIPT.md` | 2–3 minute camera-on Loom walkthrough script |
| `RUN_INSTRUCTIONS.md` | Concise setup and reproduction guide |

## Repository Structure

```text
spotter-freight-rate-ml/
├── src/
│   ├── train_predict.py          # Feature engineering, expanding CV, final training & inference
│   └── build_report.py           # 4-page PDF report generator
├── eda.py                        # Initial dataset inspection & summary
├── eda_deep.py                   # Distribution, trend, and lane diagnostics
├── eda_trap_check.py             # quote_signal monthly regime-inversion check
├── artifacts/
│   ├── cv_results.csv            # Per-split metrics for all 14 variants
│   ├── cv_summary.csv            # Mean forward CV leaderboard
│   ├── model_comparison.png      # Forward CV comparison bar chart
│   └── summary.json              # Selected model & output stats
├── data/
│   └── december_chart_predictions.csv
├── scorer_results/
│   └── candidate_december.png
├── validation_predictions.csv
├── Spotter_Freight_Rate_ML_Report.pdf
├── requirements.txt
├── requirements-modeling.txt
├── README.md
├── RUN_INSTRUCTIONS.md
└── LOOM_SCRIPT.md
```
