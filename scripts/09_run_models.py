"""Step 9: full model run. Fits every model for every test year and saves the forecasts to
outputs/forecasts/<market>/<model>.parquet. Resumable: years already done with the same settings
are skipped, so it can be stopped and restarted. Run 08_time_models.py first.

Edit the three settings below, then press Run."""
from _bootstrap import ROOT  # noqa: F401
import config
from src.models.run import run

MARKETS = ["jp", "us"]          # Japan first: smaller, finishes sooner
MODELS = config.MODELS          # ["lm", "enet", "rf", "gbrt", "nn1"]; add "nn2".."nn5" only if time allows
FAST = False                    # True = tiny grids for a quick end-to-end check (results not usable)
N_JOBS = {"jp": config.N_JOBS, "us": 8}   # US: 14 workers ran out of memory (31 GB RAM, 7 GB page file)

print("historical betas enter as:", config.BETA_INPUT, "-> forecasts in <model>" + ("_lvl" if config.BETA_INPUT == "level" else ""))
for market in MARKETS:
    run(market, models=MODELS, fast=FAST, n_jobs=N_JOBS[market])
print("done; forecasts in", config.FORECASTS)
