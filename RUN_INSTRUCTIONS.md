# Spotter Freight Rate ML Assessment (ASM-0009) — Run Instructions

All original assessment files (`Freight_Rate_ML_Assessment.pdf`, `README.md`, `score.py`, `requirements.txt`, and the four CSVs in `data/`) are preserved unchanged.

## 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt -r requirements-modeling.txt
```

## 2. Run Training, Chronological CV & Prediction Pipeline

```bash
python src/train_predict.py
```

Outputs generated:
- `validation_predictions.csv` (12,000 rows, exact `load_id,predicted_rate` schema)
- `data/december_chart_predictions.csv` (31 rows, fixed December inputs + `predicted_rate`)
- `artifacts/cv_results.csv` (per-split metrics for all 14 model variants)
- `artifacts/cv_summary.csv` (mean forward CV leaderboard)
- `artifacts/model_comparison.png` (visual model comparison chart)
- `artifacts/summary.json` (selected model and summary stats)

## 3. Run the Official Scorer

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_predictions.csv
```

Outputs generated:
- `scorer_results/candidate_december.png`

## 4. Generate the PDF Report

```bash
python src/build_report.py
```

Output generated:
- `Spotter_Freight_Rate_ML_Report.pdf`

## Deliverables Summary

| Deliverable | File |
|---|---|
| Final validation predictions | `validation_predictions.csv` |
| Completed December chart CSV | `data/december_chart_predictions.csv` |
| Official December chart PNG | `scorer_results/candidate_december.png` |
| Report PDF | `Spotter_Freight_Rate_ML_Report.pdf` |
| Solution code | `src/train_predict.py`, `src/build_report.py` |
| Dependencies | `requirements.txt` (original), `requirements-modeling.txt` |
| Loom presentation script | `LOOM_SCRIPT.md` |
