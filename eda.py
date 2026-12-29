import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path(r"d:\Workspace\Personal Projects\mrshanshuvo-repos\spotter-freight-rate-ml\data")

tr = pd.read_csv(DATA / "train_test.csv")
va = pd.read_csv(DATA / "validation.csv")
tpl = pd.read_csv(DATA / "validation_predictions_template.csv")
dec = pd.read_csv(DATA / "december_chart_inputs.csv")

print("=== SHAPES ===")
print(f"train_test: {tr.shape} | cols: {list(tr.columns)}")
print(f"validation: {va.shape} | cols: {list(va.columns)}")
print(f"template:   {tpl.shape} | cols: {list(tpl.columns)}")
print(f"december:   {dec.shape} | cols: {list(dec.columns)}")

print("\n=== HEAD (train_test) ===")
print(tr.head(5).to_string())

print("\n=== HEAD (validation) ===")
print(va.head(3).to_string())

print("\n=== HEAD (december) ===")
print(dec.head(3).to_string())

print("\n=== MISSING VALUES ===")
print("train_test:\n", tr.isna().sum())
print("validation:\n", va.isna().sum())

print("\n=== DUPLICATES ===")
print("train_test exact dups:", tr.duplicated().sum())
print("validation exact dups:", va.duplicated().sum())

print("\n=== NUMERIC SUMMARY (train_test) ===")
print(tr.describe(include="all").to_string())

print("\n=== DATE RANGES ===")
for name, df in [("train_test", tr), ("validation", va)]:
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        print(f"{name}: min={dt.min()} max={dt.max()} invalid={dt.isna().sum()}")
        print(f"  monthly counts:\n{dt.dt.to_period('M').value_counts().sort_index().tail(15).to_string()}")

print("\n=== EQUIPMENT VALUES ===")
for name, df in [("train_test", tr), ("validation", va)]:
    if "equipment" in df.columns:
        print(f"{name}: {df['equipment'].value_counts(dropna=False).to_dict()}")

print("\n=== TARGET / NUMERIC ANOMALIES ===")
for col in tr.select_dtypes(include=[np.number]).columns:
    s = tr[col]
    print(f"  {col}: min={s.min()} p1={s.quantile(0.01):.2f} p50={s.median():.2f} p99={s.quantile(0.99):.2f} max={s.max()} <=0: {(s<=0).sum()}")
if "rate" in tr.columns or "price" in tr.columns:
    tcol = "rate" if "rate" in tr.columns else "price"
    print(f"  {tcol} <= 0 rows: {(tr[tcol] <= 0).sum()}")
    print(f"  {tcol} > 20000 rows: {(tr[tcol] > 20000).sum()}")
    print(f"  {tcol} > 10000 rows: {(tr[tcol] > 10000).sum()}")

print("\n=== CITY / LANE OVERLAP ===")
for col in ("pickup", "delivery"):
    if col in tr.columns and col in va.columns:
        s_tr, s_va = set(tr[col].dropna().astype(str)), set(va[col].dropna().astype(str))
        print(f"  {col}: train={len(s_tr)} val={len(s_va)} unseen_in_val={len(s_va - s_tr)}")
        # case/whitespace check
        s_tr_n = set(tr[col].dropna().astype(str).str.strip().str.lower())
        print(f"    (after strip+lower: train unique={len(s_tr_n)})")
