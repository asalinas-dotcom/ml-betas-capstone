"""Training loop: for each test year, fit on the rolling window, tune on the validation year, and
forecast every stock-month of the test year. Forecasts are saved one file per model and year
(outputs/forecasts/<market>/<model>/<year>.parquet) with a .json of the chosen parameters, so an
interrupted run resumes. A year is recomputed when the model's settings (grid hash) change.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time

import numpy as np
import pandas as pd

import config
from src.models import estimators as est
from src.models.data import check_inputs, design, load_panel, splits, weights

log = logging.getLogger(__name__)

FAST_GRIDS = {   # smoke runs only (fast=True); never used for results
    "enet": {"alpha": [1e-3, 1e-2], "l1_ratio": [1.0, 0.0]},
    "rf": {"max_depth": [4], "max_features": [20], "n_estimators": 50, "eval_trees": [25, 50]},
    "gbrt": {"max_depth": [2], "learning_rate": [0.1], "max_iter": 100},
    "nn": {"l1": [1e-5], "lr": [1e-3]},
}


def variant_tag() -> str:
    """Folder suffix for forecasts that use level betas, so they never overwrite the first run."""
    return "" if config.BETA_INPUT == "rank" else "_lvl"


def settings_hash(model: str, fast: bool) -> str:
    key = {"model": model, "fast": fast, "grid": (FAST_GRIDS if fast else config.GRIDS).get(
        "nn" if model in config.NN_ARCH else model), "weights": config.WEIGHT_NORMALISE_BY_MONTH,
        "split": [config.TRAIN_YEARS, config.VALID_YEARS]}
    if model in config.NN_ARCH:
        key.update(arch=config.NN_ARCH[model], train=config.NN_TRAIN)
    if config.BETA_INPUT != "rank":                 # first-run hashes stay valid
        key["beta_input"] = config.BETA_INPUT
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _fit_one(model, X, y, w, s, fast, n_threads):
    if n_threads:
        os.environ["OMP_NUM_THREADS"] = str(n_threads)
        try:
            import torch
            torch.set_num_threads(n_threads)
        except ImportError:
            pass
    fit = est.get(model)
    kw = {}
    if fast:
        gkey = "nn" if model in config.NN_ARCH else model
        if gkey in FAST_GRIDS and model != "lm":
            kw["grid"] = FAST_GRIDS[gkey]
        if model in config.NN_ARCH:
            kw["seeds"] = 2
    t0 = time.perf_counter()
    predict, params, n_fits = fit(X[s.train], y[s.train], w[s.train], X[s.valid], y[s.valid], w[s.valid], **kw)
    beta_hat = predict(X[s.test])
    return s.test_year, beta_hat, params, n_fits, time.perf_counter() - t0


def run(market: str, models: list[str] | None = None, years: list[int] | None = None, fast: bool = False,
        n_jobs: int | None = None) -> None:
    panel = load_panel(market)
    X, cols = design(panel)
    y, w = panel["y"].to_numpy(float), weights(panel)
    all_splits = [s for s in splits(panel, market) if not years or s.test_year in years]
    for s in all_splits:
        check_inputs(X, y, w, s)
    n_jobs = n_jobs or config.N_JOBS
    for model in models or config.MODELS:
        h = settings_hash(model, fast)
        out = config.FORECASTS / market / (model + variant_tag() + ("_fast" if fast else ""))
        out.mkdir(parents=True, exist_ok=True)
        todo = []
        for s in all_splits:
            meta = out / f"{s.test_year}.json"
            if meta.exists() and json.loads(meta.read_text()).get("hash") == h:
                continue
            todo.append(s)
        log.info("%s %s: %d of %d years to fit", market, model, len(todo), len(all_splits))
        if not todo:
            continue
        # tree models parallelise inside one fit; the others parallelise across years
        inner = model in ("rf", "gbrt")
        if inner:
            results = (_fit_one(model, X, y, w, s, fast, None) for s in todo)
        else:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=min(n_jobs, len(todo)), return_as="generator")(
                delayed(_fit_one)(model, X, y, w, s, fast, 1) for s in todo)
        by_year = {s.test_year: s for s in todo}
        for year, beta_hat, params, n_fits, secs in results:
            s = by_year[year]
            f = panel.loc[s.test, ["sec_id", "month_end"]].assign(beta_hat=beta_hat)
            f.to_parquet(out / f"{year}.parquet", index=False)
            (out / f"{year}.json").write_text(json.dumps(
                {"hash": h, "params": params, "n_fits": n_fits, "seconds": round(secs, 1),
                 "n_train": int(s.train.sum()), "n_valid": int(s.valid.sum()), "n_test": int(s.test.sum())},
                indent=1, default=float))
            log.info("%s %s %d: %.0fs, %s", market, model, year, secs, params)
        combine(market, model + variant_tag() + ("_fast" if fast else ""))


def combine(market: str, model: str) -> pd.DataFrame:
    """Join the yearly files of one model into outputs/forecasts/<market>/<model>.parquet."""
    d = config.FORECASTS / market / model
    parts = [pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))]
    f = pd.concat(parts, ignore_index=True).sort_values(["month_end", "sec_id"])
    f.to_parquet(config.FORECASTS / market / f"{model}.parquet", index=False)
    return f
