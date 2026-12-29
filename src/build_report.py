"""Build a crisp, executive-ready PDF report for Spotter ASM-0009.

Uses matplotlib's PdfPages (already in requirements.txt) to avoid adding dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

plt.rcParams["text.parse_math"] = False

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
SCORER_DIR = ROOT / "scorer_results"
OUT_PDF = ROOT / "Spotter_Freight_Rate_ML_Report.pdf"

TEAL = "#064A56"
SLATE = "#36494E"
LIGHT_BG = "#F4F7F8"
MUTED = "#607176"
ACCENT = "#1C7C8C"


def new_page() -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(8.5, 11.0), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def draw_header(ax: plt.Axes, title: str, subtitle: str, page_num: int) -> None:
    ax.add_patch(plt.Rectangle((0, 0.91), 1, 0.09, facecolor=TEAL, edgecolor="none"))
    ax.text(0.055, 0.958, title, color="white", fontsize=16, fontweight="bold", va="center")
    ax.text(0.055, 0.928, subtitle, color="#CFE2E5", fontsize=9.2, va="center")
    ax.text(0.945, 0.025, f"Page {page_num} of 4  |  Spotter Freight Rate ML Assessment (ASM-0009)",
            color=MUTED, fontsize=8, ha="right", va="center")
    ax.plot([0.055, 0.945], [0.042, 0.042], color="#D9E2E4", linewidth=0.8)


def add_section_title(ax: plt.Axes, x: float, y: float, text: str) -> None:
    ax.text(x, y, text, color=TEAL, fontsize=11.5, fontweight="bold", va="top")
    ax.plot([x, x + 0.89], [y - 0.022, y - 0.022], color=ACCENT, linewidth=1.2)


def main() -> None:
    with open(ARTIFACTS_DIR / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    cv_summary = pd.read_csv(ARTIFACTS_DIR / "cv_summary.csv")
    cv_detail = pd.read_csv(ARTIFACTS_DIR / "cv_results.csv")
    dec_pred = pd.read_csv(ROOT / "data" / "december_chart_predictions.csv")

    with PdfPages(OUT_PDF) as pdf:
        # ------------------------------------------------------------------
        # PAGE 1: Executive Summary & Data-Quality Findings
        # ------------------------------------------------------------------
        fig, ax = new_page()
        draw_header(
            ax,
            "Freight Rate Prediction Challenge",
            "ASM-0009  |  Modeling Approach, Validation Methodology & December Forecast",
            1,
        )

        # KPI strip
        kpis = [
            ("Selected Model", summary["selected_model"]),
            ("Mean CV RAW MAE", f"${summary['selected_cv_mean']['raw_mae']:.2f}"),
            ("Mean CV CORE R²", f"{summary['selected_cv_mean']['core_r2']:.4f}"),
            ("Mean CV RAW MAPE", f"{summary['selected_cv_mean']['raw_mape']:.2f}%"),
        ]
        for i, (lbl, val) in enumerate(kpis):
            bx = 0.055 + i * 0.228
            ax.add_patch(plt.Rectangle((bx, 0.805), 0.206, 0.075, facecolor=LIGHT_BG, edgecolor="#D1DCE0", linewidth=0.8))
            ax.text(bx + 0.015, 0.860, lbl, color=MUTED, fontsize=8, va="center")
            ax.text(bx + 0.015, 0.828, val, color=TEAL, fontsize=11.5, fontweight="bold", va="center")

        add_section_title(ax, 0.055, 0.775, "1. Executive Summary")
        exec_text = (
            "We built a reproducible, leak-free freight rate prediction pipeline for Spotter's 2025 lane pricing dataset\n"
            "(48,000 labeled training loads from Jan–Oct 2025; 12,000 future validation loads from Nov–Dec 2025).\n"
            "Because the validation set is strictly in the future and contains 8 unseen cities, we avoided random K-Fold\n"
            "and city-ID memorization. Instead, we used expanding-window chronological validation (Jul, Aug, Sep–Oct)\n"
            "with coordinate-based spatial features, cyclical calendar encoding, and rate-per-mile (rpm) target scaling.\n\n"
            "On mean forward CV, LightGBM with L1 loss and market_index (LGBM_L1_withMI) achieved the best performance\n"
            "across every reported metric: RAW MAE $111.45 (26.4% below the $151.34 Ridge_noMI baseline), RAW RMSE\n"
            "$626.79, RAW MAPE 4.81%, and CORE R² 0.9959 (rpm in $1.00–$4.00/mi)."
        )
        ax.text(0.055, 0.742, exec_text, color=SLATE, fontsize=9.1, linespacing=1.42, va="top")

        add_section_title(ax, 0.055, 0.560, "2. Dataset Overview")
        ds_table = [
            ["Dataset", "Rows", "Cols", "Date Coverage", "Key Notes"],
            ["train_test.csv", "48,000", "14", "2025-01-01 to 2025-10-31", "64 cities, 4,014 lanes; target: posted_rate"],
            ["validation.csv", "12,000", "13", "2025-11-01 to 2025-12-31", "72 cities (8 unseen); 1,461 unseen-lane rows"],
            ["december_chart_inputs.csv", "31", "7", "2025-12-01 to 2025-12-31", "Fixed Lex→FW, 360 mi, Dry Van, 32,000 lb"],
        ]
        t = ax.table(cellText=ds_table[1:], colLabels=ds_table[0], loc="center", cellLoc="left",
                     bbox=[0.055, 0.425, 0.89, 0.105], colWidths=[0.24, 0.08, 0.06, 0.25, 0.37])
        t.auto_set_font_size(False)
        t.set_fontsize(7.3)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor("#D9E2E4")
            if r == 0:
                cell.set_facecolor(TEAL)
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor(LIGHT_BG)

        add_section_title(ax, 0.055, 0.395, "3. Key Data-Quality Findings & How They Were Addressed")
        dq_rows = [
            ["Issue", "Evidence Observed", "Treatment"],
            ["quote_signal trap", "Corr(qs, rpm) flips by month: +0.45..+0.49 (Jan/Feb/Mar/Jun/Sep),\n-0.43..-0.47 (Apr/May/Jul/Oct), -0.014 (Aug); missing in Dec inputs", "Dropped entirely from\nmodeling pipeline"],
            ["Negative weights", "292 train (0.61%) & 145 val (1.21%) rows < 0; abs(weight) matches\npositive distribution and retains +0.333 corr with normalized rpm", "Applied abs(weight)\nbefore imputation"],
            ["Missing values", "weight: 300 train / 165 val; market_index: 374 train / 249 val", "Train-fold median by equip\n(weight) & global (index)"],
            ["Unseen cities", "8 unseen cities in val (1,447 rows = 12.1% of val set):\nAllentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, SD", "Lat/lon, deltas, haversine\nmiles & bearing sin/cos"],
            ["Two-sided outliers", "~1.4% train rows outside rpm $1–$4/mi (range $0.33–$14.13/mi);\ninflates RAW RMSE ~5–6x vs CORE RMSE on holdouts", "Kept all rows in CV;\nused robust L1 objective"],
            ["Temporal shift", "Validation is strictly future (Nov–Dec); market_index drops from\n1.30 (May peak) to 0.89–0.96 (Sep–Dec)", "Expanding chronological\nCV; no random K-Fold"],
        ]
        t2 = ax.table(cellText=dq_rows[1:], colLabels=dq_rows[0], loc="center", cellLoc="left",
                      bbox=[0.055, 0.075, 0.89, 0.285], colWidths=[0.18, 0.49, 0.22])
        t2.auto_set_font_size(False)
        t2.set_fontsize(7.6)
        for (r, c), cell in t2.get_celld().items():
            cell.set_edgecolor("#D9E2E4")
            if r == 0:
                cell.set_facecolor(TEAL)
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor(LIGHT_BG)

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 2: Chronological Validation & Model Comparison
        # ------------------------------------------------------------------
        fig, ax = new_page()
        draw_header(
            ax,
            "Validation Strategy & Model Comparison",
            "Expanding-Window Chronological Splits  |  Jul, Aug, and Sep–Oct 2025 Holdouts",
            2,
        )

        add_section_title(ax, 0.055, 0.875, "4. Chronological Validation Setup")
        cv_text = (
            "Random K-Fold leaks future market regimes and daily market_index levels. To mirror the strictly future\n"
            "Nov–Dec 2025 validation task, all models were evaluated using three expanding-window forward splits\n"
            "(with all imputers and encoders fit strictly inside each training fold):\n"
            "  • Split 1 (Jul_2025):    Train Jan–Jun 2025  →  Validate Jul 2025   (4,912 rows)\n"
            "  • Split 2 (Aug_2025):    Train Jan–Jul 2025  →  Validate Aug 2025   (4,759 rows)\n"
            "  • Split 3 (SepOct_2025): Train Jan–Aug 2025  →  Validate Sep–Oct 2025 (9,523 rows; 2-month horizon)\n\n"
            "Because Spotter's final scoring metric is undisclosed, we kept all extreme rows in every validation split\n"
            "and tracked both RAW metrics (all rows) and CORE metrics (rpm ∈ [$1.00, $4.00/mi])."
        )
        ax.text(0.055, 0.842, cv_text, color=SLATE, fontsize=8.8, linespacing=1.40, va="top")

        # Embed model comparison figure
        img_comp = mpimg.imread(ARTIFACTS_DIR / "model_comparison.png")
        ax_img = fig.add_axes([0.055, 0.425, 0.89, 0.27])
        ax_img.imshow(img_comp)
        ax_img.axis("off")

        add_section_title(ax, 0.055, 0.400, "5. Mean Forward CV Leaderboard (All 14 Evaluated Variants)")
        top_tbl = [["Model", "MI", "Trim", "RAW MAE", "RAW RMSE", "RAW MAPE", "CORE MAE", "CORE RMSE", "CORE R²"]]
        for _, row in cv_summary.iterrows():
            top_tbl.append([
                str(row["model"]),
                "Yes" if row["use_market_index"] else "No",
                "Yes" if row["trim_core"] else "No",
                f"${row['raw_mae']:.2f}",
                f"${row['raw_rmse']:.2f}",
                f"{row['raw_mape']:.2f}%",
                f"${row['core_mae']:.2f}",
                f"${row['core_rmse']:.2f}",
                f"{row['core_r2']:.4f}",
            ])
        t3 = ax.table(cellText=top_tbl[1:], colLabels=top_tbl[0], loc="center", cellLoc="center",
                      bbox=[0.055, 0.068, 0.89, 0.300],
                      colWidths=[0.24, 0.06, 0.06, 0.11, 0.11, 0.10, 0.11, 0.11, 0.10])
        t3.auto_set_font_size(False)
        t3.set_fontsize(7.6)
        for (r, c), cell in t3.get_celld().items():
            cell.set_edgecolor("#D9E2E4")
            if r == 0:
                cell.set_facecolor(TEAL)
                cell.set_text_props(color="white", fontweight="bold")
            elif r == 1:
                cell.set_facecolor("#DCECEF")
                cell.set_text_props(fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor(LIGHT_BG)
            if c == 0 and r > 0:
                cell.get_text().set_ha("left")

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 3: Selected Model, Ablations & Final Prediction Diagnostics
        # ------------------------------------------------------------------
        fig, ax = new_page()
        draw_header(
            ax,
            "Model Selection & Feature Diagnostics",
            "Why LGBM_L1_withMI Won  |  Per-Split Breakdown & Feature Engineering",
            3,
        )

        add_section_title(ax, 0.055, 0.875, "6. Per-Split Performance of Selected Model vs Baseline")
        sel_name = summary["selected_model"]
        comp_models = ["Ridge_noMI", "HGB_L2_withMI", "LGBM_L1_noMI", sel_name]
        split_tbl = [["Split", "Model", "RAW MAE", "RAW RMSE", "RAW MAPE", "RAW R²", "CORE MAE", "CORE RMSE", "CORE R²"]]
        for sp in ["Jul_2025", "Aug_2025", "SepOct_2025"]:
            for m in comp_models:
                r = cv_detail[(cv_detail["split"] == sp) & (cv_detail["model"] == m)].iloc[0]
                split_tbl.append([
                    sp, m,
                    f"${r['raw_mae']:.2f}", f"${r['raw_rmse']:.2f}", f"{r['raw_mape']:.2f}%", f"{r['raw_r2']:.4f}",
                    f"${r['core_mae']:.2f}", f"${r['core_rmse']:.2f}", f"{r['core_r2']:.4f}",
                ])
        t4 = ax.table(cellText=split_tbl[1:], colLabels=split_tbl[0], loc="center", cellLoc="center",
                      bbox=[0.055, 0.560, 0.89, 0.285],
                      colWidths=[0.13, 0.19, 0.10, 0.10, 0.09, 0.09, 0.10, 0.10, 0.10])
        t4.auto_set_font_size(False)
        t4.set_fontsize(7.5)
        for (r, c), cell in t4.get_celld().items():
            cell.set_edgecolor("#D9E2E4")
            if r == 0:
                cell.set_facecolor(TEAL)
                cell.set_text_props(color="white", fontweight="bold")
            elif split_tbl[r][1] == sel_name:
                cell.set_facecolor("#DCECEF")
                cell.set_text_props(fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor(LIGHT_BG)

        add_section_title(ax, 0.055, 0.525, "7. Key Analytical Takeaways")
        takeaways = (
            "• Robust training dominates untrimmed L2: Extreme two-sided outliers (~1.4% of loads outside $1–$4/mi)\n"
            "  severely distorted squared-error tree splits. Switching from L2 (LGBM_L2_withMI, RAW MAE $160.54) to\n"
            "  L1 (LGBM_L1_withMI, RAW MAE $111.45) cut mean MAE by $49.09 (30.6%) and lifted CORE R² from 0.9832\n"
            "  to 0.9959. Trimmed L2 (rpm ∈ [$1, $4]) performed nearly as well ($112.03), confirming the outlier mechanism.\n\n"
            "• market_index helps consistently across multiple splits: While a single Sep–Oct split looked mixed,\n"
            "  mean forward CV across Jul, Aug, and Sep–Oct showed consistent gains from market_index for every top\n"
            "  model pair: LGBM_L1 (-$7.51 MAE), LGBM_L2_trim (-$5.93), HGB_L1 (-$5.21), and Ridge (-$13.91).\n\n"
            "• Target formulation matters: Predicting rpm = posted_rate / distance and multiplying back by distance\n"
            "  equalizes gradient influence across short (70 mi) and long (3,400 mi) hauls and guarantees positive rates.\n\n"
            "• Spatial generalization without memorization: Using pickup/delivery lat/lon, coordinate deltas, haversine\n"
            "  distance, and bearing (sin/cos) lets the model generalize cleanly to the 8 unseen cities (12.1% of val).\n\n"
            "• Model choice: LGBM_L1_withMI ranked #1 across RAW MAE, RAW RMSE, RAW MAPE, RAW R², CORE MAE,\n"
            "  CORE RMSE, and CORE R² simultaneously—with no aggressive hyperparameter tuning."
        )
        ax.text(0.055, 0.492, takeaways, color=SLATE, fontsize=8.8, linespacing=1.40, va="top")

        add_section_title(ax, 0.055, 0.220, "8. Final Output Summary Statistics")
        vs = summary["validation_pred_stats"]
        ds = summary["december_pred_stats"]
        out_tbl = [
            ["Output File", "Rows", "Min", "Median", "Mean", "Max", "Std"],
            ["validation_predictions.csv", f"{vs['count']:,}", f"${vs['min']:.2f}", f"${vs['median']:.2f}",
             f"${vs['mean']:.2f}", f"${vs['max']:.2f}", f"${vs['std']:.2f}"],
            ["data/december_chart_predictions.csv", f"{ds['count']}", f"${ds['min']:.2f}", f"${ds['median']:.2f}",
             f"${ds['mean']:.2f}", f"${ds['max']:.2f}", f"${ds['std']:.2f}"],
        ]
        t5 = ax.table(cellText=out_tbl[1:], colLabels=out_tbl[0], loc="center", cellLoc="center",
                      bbox=[0.055, 0.100, 0.89, 0.095], colWidths=[0.34, 0.09, 0.11, 0.11, 0.11, 0.12, 0.12])
        t5.auto_set_font_size(False)
        t5.set_fontsize(8.0)
        for (r, c), cell in t5.get_celld().items():
            cell.set_edgecolor("#D9E2E4")
            if r == 0:
                cell.set_facecolor(TEAL)
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor(LIGHT_BG)
            if c == 0 and r > 0:
                cell.get_text().set_ha("left")

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 4: Official December 2025 Prediction Chart & Strategy
        # ------------------------------------------------------------------
        fig, ax = new_page()
        draw_header(
            ax,
            "December 2025 Fixed-Input Forecast",
            "Official Chart Produced by score.py  |  Lexington → Fort Wayne (360 mi, Dry Van, 32,000 lb)",
            4,
        )

        add_section_title(ax, 0.055, 0.875, "9. Candidate December Chart (score.py Output)")
        img_dec = mpimg.imread(SCORER_DIR / "candidate_december.png")
        ax_dec = fig.add_axes([0.055, 0.485, 0.89, 0.355])
        ax_dec.imshow(img_dec)
        ax_dec.axis("off")

        add_section_title(ax, 0.055, 0.460, "10. Handling Missing market_index in December Inputs (No Cross-File Leakage)")
        dec_text = (
            "The fixed input file data/december_chart_inputs.csv intentionally omits market_index, quote_signal, and\n"
            "coordinates. To preserve strict evaluation integrity, we did NOT copy December market_index values from\n"
            "validation.csv.\n\n"
            "Instead, we trained a companion model with the exact same architecture and hyperparameters as our selected\n"
            "winner, excluding market_index (lgbm_l1_noMI_for_dec). Exact training coordinates for Lexington\n"
            "(36.99152, -84.99876) and Fort Wayne (41.31561, -85.36206) were looked up from train_test.csv.\n\n"
            f"The resulting 31 daily predictions range from ${dec_pred['predicted_rate'].min():.2f} to "
            f"${dec_pred['predicted_rate'].max():.2f} (mean ${dec_pred['predicted_rate'].mean():.2f},\n"
            f"std ${dec_pred['predicted_rate'].std():.2f}), reflecting day-of-week and seasonal patterns without "
            "leaking validation data.\n"
            "For reference, historical Dry Van loads on Lexington → Fort Wayne in train_test.csv (n=21) averaged\n"
            "$2.262/mi ($814.46 at 360 miles) across the full Jan–Oct 2025 season (which includes higher summer rates)."
        )
        ax.text(0.055, 0.427, dec_text, color=SLATE, fontsize=8.9, linespacing=1.42, va="top")

        add_section_title(ax, 0.055, 0.215, "11. Reproducibility & Submission Files")
        rep_text = (
            "• Pipeline script:       src/train_predict.py  (seed=42; deterministic expanding-window CV)\n"
            "• Report generator:      src/build_report.py\n"
            "• Dependencies:          requirements.txt (scorer) + requirements-modeling.txt (scikit-learn, lightgbm, scipy)\n"
            "• Official validator:    python score.py --predictions validation_predictions.csv\n"
            "                                         --december-predictions data/december_chart_predictions.csv\n"
            "• Original files:        All 8 provided assessment files preserved unchanged."
        )
        ax.text(0.055, 0.182, rep_text, color=SLATE, fontsize=8.5, family="monospace", linespacing=1.55, va="top")

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Created PDF report: {OUT_PDF}")


if __name__ == "__main__":
    main()
