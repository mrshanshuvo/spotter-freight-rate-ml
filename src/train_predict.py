"""Reproducible training, chronological validation, and prediction pipeline for ASM-0009.

Preserves all original assessment files:
- Reads from data/train_test.csv, data/validation.csv, data/validation_predictions_template.csv,
  and data/december_chart_inputs.csv without modifying them.
- Writes validation_predictions.csv and data/december_chart_predictions.csv.
- Saves validation metrics and diagnostics under artifacts/.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

RANDOM_STATE = 42
EQUIPMENT_LEVELS = ["Dry Van", "Flatbed", "Reefer"]

# Expanding-window chronological validation splits:
# (label, train_end_exclusive, val_end_exclusive)
FORWARD_SPLITS = [
    ("Jul_2025", "2025-07-01", "2025-08-01"),
    ("Aug_2025", "2025-08-01", "2025-09-01"),
    ("SepOct_2025", "2025-09-01", "2025-11-01"),
]

CORE_RPM_LOW = 1.0
CORE_RPM_HIGH = 4.0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str  # "ridge" | "hgb_l2" | "hgb_l1" | "lgbm_l2" | "lgbm_l1"
    use_market_index: bool
    trim_core: bool


MODEL_SPECS = [
    ModelSpec("Ridge_noMI", "ridge", False, False),
    ModelSpec("Ridge_withMI", "ridge", True, False),
    ModelSpec("HGB_L2_noMI", "hgb_l2", False, False),
    ModelSpec("HGB_L2_withMI", "hgb_l2", True, False),
    ModelSpec("HGB_L1_noMI", "hgb_l1", False, False),
    ModelSpec("HGB_L1_withMI", "hgb_l1", True, False),
    ModelSpec("HGB_L2_trim_noMI", "hgb_l2", False, True),
    ModelSpec("HGB_L2_trim_withMI", "hgb_l2", True, True),
    ModelSpec("LGBM_L2_noMI", "lgbm_l2", False, False),
    ModelSpec("LGBM_L2_withMI", "lgbm_l2", True, False),
    ModelSpec("LGBM_L1_noMI", "lgbm_l1", False, False),
    ModelSpec("LGBM_L1_withMI", "lgbm_l1", True, False),
    ModelSpec("LGBM_L2_trim_noMI", "lgbm_l2", False, True),
    ModelSpec("LGBM_L2_trim_withMI", "lgbm_l2", True, True),
]


def haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    r = 3958.7613
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def initial_bearing_rad(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.arctan2(y, x)


def build_city_coords(train_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    pickup_coords = (
        train_df[["pickup", "pickup_lat", "pickup_lon"]]
        .drop_duplicates("pickup")
        .set_index("pickup")
    )
    delivery_coords = (
        train_df[["delivery", "delivery_lat", "delivery_lon"]]
        .drop_duplicates("delivery")
        .set_index("delivery")
    )
    coords: dict[str, tuple[float, float]] = {}
    for city, row in pickup_coords.iterrows():
        coords[str(city)] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
    for city, row in delivery_coords.iterrows():
        coords.setdefault(str(city), (float(row["delivery_lat"]), float(row["delivery_lon"])))
    return coords


def fit_imputers(train_df: pd.DataFrame) -> dict:
    abs_w = train_df["weight"].abs()
    w_by_eq = abs_w.groupby(train_df["equipment"]).median().to_dict()
    return {
        "weight_by_equipment": {k: float(v) for k, v in w_by_eq.items()},
        "weight_global": float(abs_w.median()),
        "market_index_median": float(train_df["market_index"].median()),
        "city_coords": build_city_coords(train_df),
    }


def make_features(
    df: pd.DataFrame, imputers: dict, use_market_index: bool
) -> pd.DataFrame:
    dt = pd.to_datetime(df["date"])
    out = pd.DataFrame(index=df.index)

    # Distance transforms
    dist = df["distance"].astype(float)
    out["distance"] = dist
    out["log_distance"] = np.log(dist)
    out["inv_distance"] = 1.0 / dist

    # Weight: fix sign-flipped negative values with abs(weight), impute by equipment
    abs_w = df["weight"].astype(float).abs()
    eq_fill = df["equipment"].map(imputers["weight_by_equipment"]).fillna(imputers["weight_global"])
    out["abs_weight"] = abs_w.fillna(eq_fill)

    # Equipment
    out["equipment"] = df["equipment"].astype(str)

    # Calendar features (cyclical encoding avoids hard boundary artifacts across months)
    dow = dt.dt.dayofweek.astype(float)
    doy = dt.dt.dayofyear.astype(float)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["is_weekend"] = (dow >= 5).astype(float)

    # Coordinates (lookup from training set when omitted, as in december_chart_inputs.csv)
    coords = imputers["city_coords"]
    if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(df.columns):
        plat = df["pickup_lat"].astype(float).to_numpy()
        plon = df["pickup_lon"].astype(float).to_numpy()
        dlat = df["delivery_lat"].astype(float).to_numpy()
        dlon = df["delivery_lon"].astype(float).to_numpy()
    else:
        plat = df["pickup"].map(lambda c: coords[str(c)][0]).astype(float).to_numpy()
        plon = df["pickup"].map(lambda c: coords[str(c)][1]).astype(float).to_numpy()
        dlat = df["delivery"].map(lambda c: coords[str(c)][0]).astype(float).to_numpy()
        dlon = df["delivery"].map(lambda c: coords[str(c)][1]).astype(float).to_numpy()

    out["pickup_lat"] = plat
    out["pickup_lon"] = plon
    out["delivery_lat"] = dlat
    out["delivery_lon"] = dlon
    out["delta_lat"] = dlat - plat
    out["delta_lon"] = dlon - plon
    out["haversine_miles"] = haversine_miles(plat, plon, dlat, dlon)
    bearing = initial_bearing_rad(plat, plon, dlat, dlon)
    out["bearing_sin"] = np.sin(bearing)
    out["bearing_cos"] = np.cos(bearing)

    if use_market_index:
        if "market_index" in df.columns:
            out["market_index"] = df["market_index"].astype(float).fillna(imputers["market_index_median"])
        else:
            out["market_index"] = float(imputers["market_index_median"])

    return out


def build_pipeline(spec: ModelSpec, numeric_cols: list[str]) -> Pipeline:
    cat_cols = ["equipment"]
    ohe = OneHotEncoder(categories=[EQUIPMENT_LEVELS], handle_unknown="ignore", sparse_output=False)

    if spec.family == "ridge":
        pre = ColumnTransformer([("num", StandardScaler(), numeric_cols), ("cat", ohe, cat_cols)])
        model = Ridge(alpha=1.0)
    elif spec.family == "hgb_l2":
        pre = ColumnTransformer([("num", "passthrough", numeric_cols), ("cat", ohe, cat_cols)])
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            random_state=RANDOM_STATE,
        )
    elif spec.family == "hgb_l1":
        pre = ColumnTransformer([("num", "passthrough", numeric_cols), ("cat", ohe, cat_cols)])
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            random_state=RANDOM_STATE,
        )
    elif spec.family == "lgbm_l2":
        pre = ColumnTransformer([("num", "passthrough", numeric_cols), ("cat", ohe, cat_cols)])
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample_for_bin=50000,
            colsample_bytree=0.9,
            subsample=0.9,
            subsample_freq=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    elif spec.family == "lgbm_l1":
        pre = ColumnTransformer([("num", "passthrough", numeric_cols), ("cat", ohe, cat_cols)])
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample_for_bin=50000,
            colsample_bytree=0.9,
            subsample=0.9,
            subsample_freq=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unknown model family: {spec.family}")

    return Pipeline([("pre", pre), ("model", model)])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_forward_cv(train_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    dt = pd.to_datetime(train_df["date"])
    rpm_all = (train_df["posted_rate"] / train_df["distance"]).to_numpy()

    for split_name, train_end, val_end in FORWARD_SPLITS:
        tr_mask = (dt < pd.Timestamp(train_end)).to_numpy()
        va_mask = ((dt >= pd.Timestamp(train_end)) & (dt < pd.Timestamp(val_end))).to_numpy()

        df_tr = train_df.loc[tr_mask].copy()
        df_va = train_df.loc[va_mask].copy()
        imputers = fit_imputers(df_tr)

        y_tr_rpm = rpm_all[tr_mask]
        y_va_rate = df_va["posted_rate"].to_numpy()
        va_dist = df_va["distance"].to_numpy()
        core_tr_mask = (y_tr_rpm >= CORE_RPM_LOW) & (y_tr_rpm <= CORE_RPM_HIGH)
        va_rpm = rpm_all[va_mask]
        core_va_mask = (va_rpm >= CORE_RPM_LOW) & (va_rpm <= CORE_RPM_HIGH)

        for spec in MODEL_SPECS:
            X_tr = make_features(df_tr, imputers, spec.use_market_index)
            X_va = make_features(df_va, imputers, spec.use_market_index)
            numeric_cols = [c for c in X_tr.columns if c != "equipment"]

            fit_mask = core_tr_mask if spec.trim_core else np.ones(len(df_tr), dtype=bool)
            pipe = build_pipeline(spec, numeric_cols)
            pipe.fit(X_tr.loc[fit_mask], y_tr_rpm[fit_mask])

            pred_rpm = np.clip(pipe.predict(X_va), 0.1, None)
            pred_rate = pred_rpm * va_dist

            raw_m = compute_metrics(y_va_rate, pred_rate)
            core_m = compute_metrics(y_va_rate[core_va_mask], pred_rate[core_va_mask])

            rows.append(
                {
                    "model": spec.name,
                    "family": spec.family,
                    "use_market_index": spec.use_market_index,
                    "trim_core": spec.trim_core,
                    "split": split_name,
                    "n_train": int(fit_mask.sum()),
                    "n_val": int(len(df_va)),
                    "n_val_core": int(core_va_mask.sum()),
                    "raw_mae": raw_m["mae"],
                    "raw_rmse": raw_m["rmse"],
                    "raw_mape": raw_m["mape"],
                    "raw_r2": raw_m["r2"],
                    "core_mae": core_m["mae"],
                    "core_rmse": core_m["rmse"],
                    "core_mape": core_m["mape"],
                    "core_r2": core_m["r2"],
                }
            )
            print(
                f"[{split_name}] {spec.name:<20s} | "
                f"RAW MAE=${raw_m['mae']:6.2f} RMSE=${raw_m['rmse']:6.2f} MAPE={raw_m['mape']:4.2f}% | "
                f"CORE MAE=${core_m['mae']:6.2f} RMSE=${core_m['rmse']:6.2f} R2={core_m['r2']:.4f}"
            )

    return pd.DataFrame(rows)


def plot_model_comparison(agg_df: pd.DataFrame, out_path: Path) -> None:
    order = agg_df.sort_values("raw_mae", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=180, sharey=True)

    colors = ["#064A56" if i == 0 else ("#2A7F8E" if not mi else "#7A8E94")
              for i, mi in enumerate(order["use_market_index"])]

    axes[0].barh(order["model"], order["raw_mae"], color=colors)
    axes[0].invert_yaxis()
    axes[0].set_title("Mean Forward CV — RAW MAE ($)", loc="left", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("MAE ($)")
    axes[0].grid(axis="x", color="#D9E2E4", linewidth=0.8)
    axes[0].spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(order["raw_mae"]):
        axes[0].text(v + 0.8, i, f"${v:.2f}", va="center", fontsize=8)

    axes[1].barh(order["model"], order["core_rmse"], color=colors)
    axes[1].set_title("Mean Forward CV — CORE RMSE ($)", loc="left", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("RMSE ($) [rpm in 1.0–4.0]")
    axes[1].grid(axis="x", color="#D9E2E4", linewidth=0.8)
    axes[1].spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(order["core_rmse"]):
        axes[1].text(v + 0.8, i, f"${v:.2f}", va="center", fontsize=8)

    fig.suptitle(
        "Expanding-Window Chronological Validation (Jul, Aug, Sep–Oct 2025)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train_test.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    tpl_df = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    dec_df = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")

    print("=== Running expanding-window chronological CV ===")
    cv_df = evaluate_forward_cv(train_df)
    cv_df.to_csv(ARTIFACTS_DIR / "cv_results.csv", index=False)

    agg_df = (
        cv_df.groupby(["model", "family", "use_market_index", "trim_core"], as_index=False)[
            ["raw_mae", "raw_rmse", "raw_mape", "raw_r2", "core_mae", "core_rmse", "core_mape", "core_r2"]
        ]
        .mean()
        .sort_values("raw_mae", ascending=True)
        .reset_index(drop=True)
    )
    agg_df.to_csv(ARTIFACTS_DIR / "cv_summary.csv", index=False)

    best_row = agg_df.iloc[0]
    best_spec = next(s for s in MODEL_SPECS if s.name == best_row["model"])
    print("\n=== Mean Forward CV Leaderboard (sorted by RAW MAE) ===")
    print(
        agg_df[["model", "raw_mae", "raw_rmse", "raw_mape", "raw_r2", "core_mae", "core_rmse", "core_r2"]]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nSelected final model: {best_spec.name}")

    plot_model_comparison(agg_df, ARTIFACTS_DIR / "model_comparison.png")

    # Fit final validation model on all train_test.csv
    full_imputers = fit_imputers(train_df)
    full_rpm = (train_df["posted_rate"] / train_df["distance"]).to_numpy()
    fit_mask = (
        (full_rpm >= CORE_RPM_LOW) & (full_rpm <= CORE_RPM_HIGH)
        if best_spec.trim_core
        else np.ones(len(train_df), dtype=bool)
    )

    X_full_val = make_features(train_df, full_imputers, best_spec.use_market_index)
    X_val = make_features(val_df, full_imputers, best_spec.use_market_index)
    val_num_cols = [c for c in X_full_val.columns if c != "equipment"]

    val_pipe = build_pipeline(best_spec, val_num_cols)
    val_pipe.fit(X_full_val.loc[fit_mask], full_rpm[fit_mask])
    val_pred_rpm = np.clip(val_pipe.predict(X_val), 0.1, None)
    val_pred_rate = val_pred_rpm * val_df["distance"].to_numpy()

    # Align strictly to validation_predictions_template.csv
    pred_map = pd.Series(val_pred_rate, index=val_df["load_id"].astype(str))
    out_val = tpl_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map).round(2)
    if out_val["predicted_rate"].isna().any() or (out_val["predicted_rate"] <= 0).any():
        raise RuntimeError("Invalid values generated in validation_predictions.csv")
    out_val_path = ROOT / "validation_predictions.csv"
    out_val.to_csv(out_val_path, index=False)

    # December chart predictions: never pull market_index from validation.csv
    if not best_spec.use_market_index:
        dec_spec = best_spec
        dec_strategy = "same_model_no_market_index"
        dec_pipe = val_pipe
    else:
        dec_spec = ModelSpec(
            name=f"{best_spec.family}_noMI_for_dec",
            family=best_spec.family,
            use_market_index=False,
            trim_core=best_spec.trim_core,
        )
        dec_strategy = "companion_no_market_index_same_architecture"
        X_full_dec = make_features(train_df, full_imputers, False)
        dec_num_cols = [c for c in X_full_dec.columns if c != "equipment"]
        dec_pipe = build_pipeline(dec_spec, dec_num_cols)
        dec_pipe.fit(X_full_dec.loc[fit_mask], full_rpm[fit_mask])

    X_dec = make_features(dec_df, full_imputers, False)
    dec_pred_rpm = np.clip(dec_pipe.predict(X_dec), 0.1, None)
    dec_pred_rate = dec_pred_rpm * dec_df["distance"].to_numpy()

    out_dec = dec_df.copy()
    out_dec["predicted_rate"] = np.round(dec_pred_rate, 2)
    out_dec_path = DATA_DIR / "december_chart_predictions.csv"
    out_dec.to_csv(out_dec_path, index=False)

    summary = {
        "selected_model": best_spec.name,
        "selected_family": best_spec.family,
        "selected_use_market_index": best_spec.use_market_index,
        "selected_trim_core": best_spec.trim_core,
        "selected_cv_mean": {
            k: round(float(best_row[k]), 4)
            for k in ["raw_mae", "raw_rmse", "raw_mape", "raw_r2", "core_mae", "core_rmse", "core_mape", "core_r2"]
        },
        "december_strategy": dec_strategy,
        "december_model": dec_spec.name,
        "validation_pred_stats": {
            "count": int(len(out_val)),
            "min": round(float(out_val["predicted_rate"].min()), 2),
            "median": round(float(out_val["predicted_rate"].median()), 2),
            "mean": round(float(out_val["predicted_rate"].mean()), 2),
            "max": round(float(out_val["predicted_rate"].max()), 2),
            "std": round(float(out_val["predicted_rate"].std()), 2),
        },
        "december_pred_stats": {
            "count": int(len(out_dec)),
            "min": round(float(out_dec["predicted_rate"].min()), 2),
            "median": round(float(out_dec["predicted_rate"].median()), 2),
            "mean": round(float(out_dec["predicted_rate"].mean()), 2),
            "max": round(float(out_dec["predicted_rate"].max()), 2),
            "std": round(float(out_dec["predicted_rate"].std()), 2),
        },
        "features_used": val_num_cols + ["equipment"],
        "train_fit_rows": int(fit_mask.sum()),
        "train_total_rows": int(len(train_df)),
        "dropped_features": ["quote_signal"],
        "random_state": RANDOM_STATE,
    }
    with open(ARTIFACTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved: {out_val_path}")
    print(f"Saved: {out_dec_path}")
    print(f"Saved: {ARTIFACTS_DIR / 'summary.json'}")
    print(f"December strategy: {dec_strategy} ({dec_spec.name})")
    print(
        f"Validation pred stats: min=${summary['validation_pred_stats']['min']:.2f}, "
        f"median=${summary['validation_pred_stats']['median']:.2f}, "
        f"max=${summary['validation_pred_stats']['max']:.2f}"
    )
    print(
        f"December pred stats: min=${summary['december_pred_stats']['min']:.2f}, "
        f"mean=${summary['december_pred_stats']['mean']:.2f}, "
        f"max=${summary['december_pred_stats']['max']:.2f}"
    )


if __name__ == "__main__":
    main()
