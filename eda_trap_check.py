import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path(r"d:\Workspace\Personal Projects\mrshanshuvo-repos\spotter-freight-rate-ml\data")
tr = pd.read_csv(DATA / "train_test.csv")
tr["date"] = pd.to_datetime(tr["date"])
tr["rpm"] = tr["posted_rate"] / tr["distance"]
tr["month"] = tr["date"].dt.to_period("M")

print("=== MONTHLY CORRELATION WITH rpm ===")
for m, g in tr.groupby("month"):
    c_qs = g["quote_signal"].corr(g["rpm"])
    c_mi = g["market_index"].corr(g["rpm"])
    c_wt = g["weight"].abs().corr(g["rpm"])
    c_ds = g["distance"].corr(g["rpm"])
    print(f"  {m}: corr(qs,rpm)={c_qs:+.3f} | corr(mi,rpm)={c_mi:+.3f} | corr(|wt|,rpm)={c_wt:+.3f} | corr(dist,rpm)={c_ds:+.3f} | mean(rpm/qs)={(g['rpm']/g['quote_signal']).median():.3f}")

print("\n=== CHECK OUTLIER RATE ON CLEAN CORE (|rpm/qs - 1| < 0.05) ===")
for m, g in tr.groupby("month"):
    frac = ((g["rpm"] - g["quote_signal"]).abs() < 0.05).mean()
    print(f"  {m}: within $0.05/mi of quote_signal: {frac:.3f}")

print("\n=== CHECK WHEN quote_signal != rpm ===")
bad = tr[(tr["rpm"] - tr["quote_signal"]).abs() > 0.10]
print(f"Rows with |rpm - quote_signal| > 0.10: {len(bad)} / {len(tr)}")
print(bad.groupby("month").size().to_string())
print("\nSample rows where |rpm - quote_signal| > 0.10 (first 10):")
print(bad[["date", "distance", "equipment", "weight", "market_index", "quote_signal", "rpm", "posted_rate"]].head(10).to_string())
print("\nDifference (rpm - quote_signal) quantiles:")
print((tr["rpm"] - tr["quote_signal"]).describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
