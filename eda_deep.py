import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path(r"d:\Workspace\Personal Projects\mrshanshuvo-repos\spotter-freight-rate-ml\data")
tr = pd.read_csv(DATA / "train_test.csv")
va = pd.read_csv(DATA / "validation.csv")
dec = pd.read_csv(DATA / "december_chart_inputs.csv")

tr["date"] = pd.to_datetime(tr["date"])
va["date"] = pd.to_datetime(va["date"])
tr["rpm"] = tr["posted_rate"] / tr["distance"]

print("=== VALIDATION WEIGHT ANOMALIES ===")
print("val weight < 0:", (va["weight"] < 0).sum(), "| min:", va["weight"].min(), "| max:", va["weight"].max())
print("train weight < 0:", (tr["weight"] < 0).sum())

print("\n=== RATE PER MILE (posted_rate / distance) ===")
print(tr["rpm"].describe(percentiles=[0.001, 0.005, 0.01, 0.05, 0.5, 0.95, 0.99, 0.995, 0.999]))
print("\nLowest 5 rpm rows:")
print(tr.nsmallest(5, "rpm")[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]].to_string())
print("\nHighest 5 rpm rows:")
print(tr.nlargest(5, "rpm")[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]].to_string())

print("\n=== CORRELATION WITH rpm & posted_rate ===")
print(tr[["distance", "weight", "market_index", "quote_signal", "rpm", "posted_rate"]].corr()[["rpm", "posted_rate"]].to_string())

print("\n=== MONTHLY TREND (train_test vs val) ===")
tr["month"] = tr["date"].dt.to_period("M")
va["month"] = va["date"].dt.to_period("M")
print("TRAIN monthly mean market_index, quote_signal, rpm:")
print(tr.groupby("month")[["market_index", "quote_signal", "rpm"]].mean().round(4).to_string())
print("\nVAL monthly mean market_index, quote_signal:")
print(va.groupby("month")[["market_index", "quote_signal"]].mean().round(4).to_string())

print("\n=== DAY OF WEEK PATTERN (train rpm) ===")
tr["dow"] = tr["date"].dt.dayofweek
print(tr.groupby("dow")["rpm"].agg(["count", "mean", "median"]).round(4).to_string())

print("\n=== LEXINGTON -> FORT WAYNE IN TRAIN ===")
lf = tr[(tr["pickup"] == "Lexington") & (tr["delivery"] == "Fort Wayne")]
print(f"Exact matches: {len(lf)}")
if len(lf):
    print(lf[["date", "distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]].head(10).to_string())
print("Lexington in train?", (tr["pickup"] == "Lexington").sum(), "| Fort Wayne in train?", (tr["delivery"] == "Fort Wayne").sum())
print("Lexington->Fort Wayne in val?", ((va["pickup"] == "Lexington") & (va["delivery"] == "Fort Wayne")).sum())
print("Val Dec market_index by day (first 5 & last 5):")
vd = va[va["month"] == "2025-12"].groupby("date")[["market_index", "quote_signal"]].mean().round(4)
print(pd.concat([vd.head(5), vd.tail(5)]).to_string())

print("\n=== RATIO: rpm / quote_signal ===")
ratio = tr["rpm"] / tr["quote_signal"]
print(ratio.describe(percentiles=[0.001, 0.005, 0.01, 0.5, 0.99, 0.995, 0.999]))
print("Extreme outliers (rpm/quote_signal < 0.3 or > 3.0):", ((ratio < 0.3) | (ratio > 3.0)).sum())
