# Loom Presentation Script (2–3 Minutes, Camera On)

> Target pace: ~135–145 words/minute (~350–400 words total = ~2.5 minutes).

---

## 0:00 – 0:20 | Intro & Problem Framing
Hi everyone — I'm presenting my solution for Spotter's Freight Rate Prediction Challenge. We're predicting `posted_rate` for 12,000 future loads in November–December 2025, trained on 48,000 historical loads from January through October 2025, plus a 31-day fixed-input forecast for Lexington to Fort Wayne in December.

## 0:20 – 1:05 | EDA & Data-Quality Fixes
Exploring the data turned up five critical issues that shaped the pipeline:
1. **`quote_signal` is a regime-inverting trap.** In Jan, Feb, Mar, Jun, and Sep it correlates positively with rate-per-mile (`+0.45` to `+0.49`), but in Apr, May, Jul, and Oct it flips strongly negative (`-0.43` to `-0.47`), and in Aug it collapses near zero. It's also missing from the December inputs—so I dropped it completely.
2. **Sign-flipped negative weights.** 292 train rows and 145 validation rows had negative weights. Matched against positive-weight loads of the same equipment, distance, and month, their pricing matches `abs(weight)`, so I fixed them with `abs(weight)`.
3. **Missing values** in `weight` and `market_index` were imputed strictly inside each training fold using equipment-level and global medians.
4. **Eight unseen cities in validation** (about 12% of loads). Rather than memorizing city IDs, I used coordinate features—lat/lon, deltas, haversine miles, and bearing sin/cos—so the model generalizes spatially.
5. **Two-sided extreme outliers** (~1.4% of rows outside `$1–$4/mi`) that inflate raw RMSE by roughly 5–6x.

## 1:05 – 1:45 | Validation Strategy & Model Choice
Because validation is strictly in the future, random K-Fold would leak market regimes. I used three expanding-window chronological splits—validating on July, August, and a two-month Sep–Oct holdout—keeping all extreme outliers in validation and tracking both raw and core metrics.

I predicted rate-per-mile (`posted_rate / distance`) and multiplied back by distance so short and long hauls carry balanced loss. Features stay compact: distance transforms (`distance`, `log`, `1/distance`), `abs_weight`, equipment one-hot, cyclical day-of-week/day-of-year and weekend flags, coordinate deltas/haversine/bearing, and `market_index`. Across 14 variants comparing Ridge, HistGradientBoosting, and LightGBM—with and without `market_index`, and L2 vs L1 vs trimmed training—**`LGBM_L1_withMI`** won across every single metric: **$111.45 raw MAE** (26.4% better than the $151.34 Ridge baseline), **4.81% MAPE**, and **0.9959 core R²**. Notably, L1 loss cut MAE by $49.09 versus untrimmed L2 LightGBM because it's robust to those extreme outliers.

## 1:45 – 2:15 | Code & December Chart Walkthrough
Show briefly on screen: `src/train_predict.py` (clean leak-free `fit_imputers`, `make_features`, `evaluate_forward_cv`, `build_pipeline`), and `scorer_results/candidate_december.png`.

For the December chart, `market_index` isn't provided, and I deliberately did **not** copy it from `validation.csv`. Instead, I used a companion `LGBM_L1` model with the exact same architecture trained without `market_index`, producing realistic daily predictions between **$776 and $796**.

## 2:15 – 2:30 | Wrap-Up
Running the official `score.py` passed both the 12,000 validation rows and 31 December rows cleanly. Everything—code, dependencies, run instructions, and the PDF report—is reproducible and ready for review. Thanks!
