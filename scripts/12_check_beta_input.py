"""Step 12 (diagnostic): do the ML models improve when the historical betas enter as levels instead
of ranks? Fits a few models with the FAST grids and level betas (forecasts go to
outputs/forecasts/<market>/<model>_lvl_fast/, nothing from the main run is touched), then
compares them with the existing fast-check forecasts that used ranked betas.

Press Run. US about 30-60 minutes, Japan about 10."""
from _bootstrap import ROOT  # noqa: F401
import pandas as pd

import config
from src.evaluation.stats import accuracy_table
from src.evaluation.run import TABLES
from src.models.run import run

MARKETS = ["jp", "us"]
MODELS = ["lm", "enet", "rf", "nn1"]
N_JOBS = {"jp": config.N_JOBS, "us": 8}

config.BETA_INPUT = "level"
for market in MARKETS:
    run(market, models=MODELS, fast=True, n_jobs=N_JOBS[market])

# compare: ranked (first fast check) vs level, on the same rows
for market in MARKETS:
    lo, hi = config.TEST_YEARS[market]
    p = pd.read_parquet(config.FEATURES / market / "panel.parquet",
                        columns=["sec_id", "month_end", "y", "w", "has_target"])
    p["sec_id"] = p["sec_id"].astype(str)
    p = p[p["has_target"] & p["month_end"].dt.year.between(lo, hi)]
    cols = []
    for name, file in [("ols_1y_d", "ols_1y_d"), ("long_memo", "long_memo")] + \
            [(f"{m}_rank", f"{m}_fast") for m in MODELS] + [(f"{m}_level", f"{m}_lvl_fast") for m in MODELS]:
        f = pd.read_parquet(config.FORECASTS / market / f"{file}.parquet")
        f["sec_id"] = f["sec_id"].astype(str)
        p = p.merge(f.rename(columns={"beta_hat": name}), on=["sec_id", "month_end"], how="left")
        cols.append(name)
    p = p.dropna(subset=cols)
    p["wn"] = p["w"] / p.groupby("month_end")["w"].transform("sum")
    t = accuracy_table(p, cols)[["vw_mse", "ew_mse", "mse_vs_base_%", "dm_t_vs_base"]]
    TABLES.joinpath(market).mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES / market / "beta_input_check.csv", float_format="%.6g")
    print(f"\n{market.upper()}  ({p['month_end'].nunique()} months, fast grids)")
    print(t.round(2).to_string())
