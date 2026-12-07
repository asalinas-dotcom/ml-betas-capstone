"""Step 7: canonical tables -> model panels (data/features/us and data/features/jp).
Run after 02 (DTB3, FF48 codes), 03 and 05."""
from _bootstrap import ROOT  # noqa: F401
import pandas as pd

import config
from src.features.build import build

for market in ("jp", "us"):
    if not (config.CANON / market / "securities.parquet").exists():
        print(f"skip {market}: canonical tables not built")
        continue
    p = build(market)
    per_month = p[p["has_target"]].groupby("month_end").size()
    y = p.dropna(subset=["y"])
    print(f"\n{market.upper()}: {len(p):,} stock-months, {p['month_end'].min():%Y-%m} to {p['month_end'].max():%Y-%m}; "
          f"with a target: mean {per_month.mean():,.0f} stocks a month (min {per_month.min():,} / max {per_month.max():,})")
    if p["price_ok"].any():
        rob = p[p["has_target"] & p["price_ok"]].groupby("month_end").size()
        print(f"  robustness sample (price >= ${config.MIN_PRICE_ROBUST:.0f}): mean {rob.mean():,.0f} stocks a month")
    print(f"  target available {y.shape[0] / len(p):.1%}; value-weighted mean target "
          f"{(y['y'] * y['w']).sum() / y['w'].sum():.3f}")
    for c in ("raw_ols_3m_d", "raw_ols_1y_d", "raw_ols_5y_m"):
        print(f"  corr({c}, target) = {y[c].corr(y['y']):.3f}")
