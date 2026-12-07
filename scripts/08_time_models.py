"""Step 8: timing run. Fits each model ONCE at its most expensive grid point on the largest
training window, then extrapolates to the full grid and all test years. Nothing is saved except
outputs/timing.json. Run this before the full model run (09)."""
import json
import time

from _bootstrap import ROOT  # noqa: F401
import numpy as np

import config
from src.models import estimators as est
from src.models.data import design, load_panel, splits, weights

EFFECTIVE_SPEEDUP = 11.0   # across-year parallelism with 14 workers (8 workers = 1.00, 14 = 1.77; ~8 x 1.77 x 0.8)


def timed(f):
    t0 = time.perf_counter()
    f()
    return time.perf_counter() - t0


report = {}
for market in ("us", "jp"):
    if not (config.FEATURES / market / "panel.parquet").exists():
        continue
    panel = load_panel(market)
    X, _ = design(panel)
    y, w = panel["y"].to_numpy(float), weights(panel)
    sp = splits(panel, market)
    s = max(sp, key=lambda s: s.train.sum())
    Xtr, ytr, wtr = X[s.train], y[s.train], w[s.train]
    Xva, yva, wva = X[s.valid], y[s.valid], w[s.valid]
    print(f"\n{market.upper()}: largest window = test year {s.test_year}: {s.train.sum():,} training rows, "
          f"{s.valid.sum():,} validation rows, {X.shape[1]} predictors; {len(sp)} test years")
    g = config.GRIDS
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet
    import torch
    torch.set_num_threads(1)

    rows = {}
    t = timed(lambda: est.fit_lm(Xtr, ytr, wtr))
    rows["lm"] = (t, 1, "across years")
    t = timed(lambda: ElasticNet(alpha=min(g["enet"]["alpha"]), l1_ratio=0.5, max_iter=5000)
              .fit(Xtr, ytr, sample_weight=wtr * len(wtr)))
    rows["enet"] = (t, len(g["enet"]["alpha"]) * len(g["enet"]["l1_ratio"]), "across years")
    t = timed(lambda: RandomForestRegressor(n_estimators=g["rf"]["n_estimators"], max_depth=max(g["rf"]["max_depth"]),
                                            max_features=max(g["rf"]["max_features"]), n_jobs=config.N_JOBS,
                                            random_state=0).fit(Xtr, ytr, sample_weight=wtr))
    rows["rf"] = (t, len(g["rf"]["max_depth"]) * len(g["rf"]["max_features"]), "inside each fit")
    t = timed(lambda: HistGradientBoostingRegressor(max_depth=max(g["gbrt"]["max_depth"]), max_leaf_nodes=None,
                                                    learning_rate=0.01, max_iter=g["gbrt"]["max_iter"],
                                                    early_stopping=False).fit(Xtr, ytr, sample_weight=wtr))
    rows["gbrt"] = (t, len(g["gbrt"]["max_depth"]) * len(g["gbrt"]["learning_rate"]), "inside each fit")
    t = timed(lambda: est._train_nn(tuple(config.NN_ARCH["nn1"]), Xtr, ytr, wtr, Xva, yva, wva,
                                    l1=1e-5, lr=1e-3, seed=0))
    rows["nn1"] = (t, len(g["nn"]["l1"]) * len(g["nn"]["lr"]) + config.NN_TRAIN["seeds"], "across years")

    print(f"{'model':6s} {'one fit':>10s} {'fits/year':>10s} {'per year':>10s} {'all years':>11s}  parallel")
    total = 0.0
    for m, (t, k, par) in rows.items():
        per_year = t * k
        hours = per_year * len(sp) / (EFFECTIVE_SPEEDUP if par == "across years" else 1.0) / 3600
        total += hours
        print(f"{m:6s} {t:9.1f}s {k:10d} {per_year / 60:9.1f}m {hours:10.2f}h  {par}")
        report[f"{market}_{m}"] = {"one_fit_s": t, "fits_per_year": k, "hours_all_years": hours}
    nn_more = rows["nn1"][0] * rows["nn1"][1] * len(sp) / EFFECTIVE_SPEEDUP / 3600 * 4 * 1.3
    print(f"TOTAL {market.upper()} (upper bound: every grid point priced at the most expensive one): {total:.1f} h")
    print(f"  NN_2 to NN_5 would add about {nn_more:.1f} h")
    report[f"{market}_total_hours"] = total

(config.OUTPUTS).mkdir(exist_ok=True)
(config.OUTPUTS / "timing.json").write_text(json.dumps(report, indent=1))
print(f"\nSaved {config.OUTPUTS / 'timing.json'}")
