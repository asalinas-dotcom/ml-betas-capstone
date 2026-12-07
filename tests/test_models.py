"""Tests for the model layer: embargo, design, each estimator, and the resumable run loop."""
import json

import numpy as np
import pandas as pd
import pytest

import config
from src.models import estimators as est
from src.models import run as mr
from src.models.data import Split, check_embargo, design, lm_design, splits

D = pd.Timestamp


def _panel(seed=0, n=60, years=range(1990, 2005)):
    """A small feature panel where the target is a known function of two predictors."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(f"{years[0]}-01-31", f"{years[-1]}-12-31", freq="ME")
    p = pd.DataFrame({"sec_id": np.tile([f"S{i}" for i in range(n)], len(months)),
                      "month_end": np.repeat(months, n)})
    for c in config.RANKED:
        p[c] = rng.uniform(-1, 1, len(p))
    for b in config.HIST_BETAS:                          # level betas: same ordering as the ranks
        p[f"raw_{b}"] = 1.0 + 0.5 * p[b]
    p["dfy"] = 0.01 + 0.005 * np.sin(np.arange(len(p)) / 500)
    p["industry"] = np.where(p["sec_id"].str[1:].astype(int) % 3 == 0, "A", "B")
    p["y"] = 1.0 + 0.4 * p["ols_1y_d"] + 0.2 * np.maximum(p["me"], 0) + rng.normal(0, 0.05, len(p))
    p["has_target"] = True
    p["target_end"] = p["month_end"] + pd.offsets.MonthEnd(12)
    p["w"] = rng.uniform(1, 10, len(p))
    return p


def test_splits_respect_embargo_and_windows(monkeypatch):
    monkeypatch.setitem(config.TEST_YEARS, "jp", (2002, 2004))
    p = _panel()
    sp = splits(p, "jp")
    s = sp[0]
    assert s.test_year == 2002 and s.fit_date == D("2001-12-31")
    assert p.loc[s.valid, "month_end"].dt.year.unique().tolist() == [2000]
    assert sorted(p.loc[s.train, "month_end"].dt.year.unique()) == list(range(1991, 2000))
    assert p.loc[s.train | s.valid, "target_end"].max() <= s.fit_date


def test_embargo_check_catches_a_leaky_split():
    p = _panel()
    me = p["month_end"]
    leaky = Split(2002, D("2001-12-31"), train=(me.dt.year <= 2000).to_numpy(),
                  valid=(me.dt.year == 2001).to_numpy(), test=(me.dt.year == 2002).to_numpy())
    with pytest.raises(AssertionError, match="embargo"):
        check_embargo(p, leaky)


def test_design_and_lm_columns():
    p = _panel()
    X, cols = design(p)
    assert X.shape[1] == len(config.RANKED) + 1 + 1 and cols[-1] == "ind_B"
    Z = lm_design(X)
    assert Z.shape[1] == 1 + 1 + len(config.RANKED) + 1 + len(config.RANKED)


@pytest.mark.parametrize("model", ["lm", "enet", "rf", "gbrt", "nn1"])
def test_each_model_beats_a_constant(model, monkeypatch):
    monkeypatch.setitem(config.NN_TRAIN, "epochs", 40)
    monkeypatch.setitem(config.NN_TRAIN, "batch", 100)      # tiny test data: several batches per epoch
    p = _panel(n=40, years=range(2000, 2004))
    X, _ = design(p)
    y, w = p["y"].to_numpy(), p["w"].to_numpy() / p["w"].mean()
    yr = p["month_end"].dt.year.to_numpy()
    tr, va, te = yr <= 2001, yr == 2002, yr == 2003
    kw = {}
    if model != "lm":
        kw["grid"] = mr.FAST_GRIDS["nn" if model == "nn1" else model]
    if model == "nn1":
        kw["seeds"] = 1
    if model == "rf":
        kw["n_jobs"] = 1
    predict, params, n = est.get(model)(X[tr], y[tr], w[tr], X[va], y[va], w[va], **kw)
    mse = est.vw_mse(y[te], predict(X[te]), w[te])
    const = est.vw_mse(y[te], np.full(te.sum(), np.average(y[tr], weights=w[tr])), w[te])
    assert mse < 0.8 * const, (model, mse, const)


def test_run_saves_forecasts_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FEATURES", tmp_path / "features")
    monkeypatch.setattr(config, "FORECASTS", tmp_path / "forecasts")
    monkeypatch.setitem(config.TEST_YEARS, "jp", (2002, 2003))
    (tmp_path / "features" / "jp").mkdir(parents=True)
    _panel(n=30).to_parquet(tmp_path / "features" / "jp" / "panel.parquet")
    mr.run("jp", models=["lm"], fast=True, n_jobs=1)
    tag = mr.variant_tag()                                       # "_lvl" with level betas (M10)
    f = pd.read_parquet(tmp_path / "forecasts" / "jp" / f"lm{tag}_fast.parquet")
    assert list(f.columns) == ["sec_id", "month_end", "beta_hat"]
    assert f["month_end"].dt.year.unique().tolist() == [2002, 2003] and f["beta_hat"].notna().all()
    meta = json.loads((tmp_path / "forecasts" / "jp" / f"lm{tag}_fast" / "2002.json").read_text())
    stamp = (tmp_path / "forecasts" / "jp" / f"lm{tag}_fast" / "2002.parquet").stat().st_mtime
    mr.run("jp", models=["lm"], fast=True, n_jobs=1)           # second run: nothing to refit
    assert (tmp_path / "forecasts" / "jp" / f"lm{tag}_fast" / "2002.parquet").stat().st_mtime == stamp
    assert meta["n_train"] > 0 and meta["hash"] == mr.settings_hash("lm", True)


def test_beta_levels_are_winsorized_levels(monkeypatch):
    p = _panel(n=400, years=range(1990, 1991))
    p.loc[0, "raw_ols_1y_d"] = 50.0                      # an outlier in January 1990
    monkeypatch.setattr(config, "BETA_INPUT", "level")
    X, _ = design(p)
    k = list(config.HIST_BETAS).index("ols_1y_d")
    jan = (p["month_end"] == p["month_end"].min()).to_numpy()
    assert X[0, k] < 2.0                                  # clipped at the 99.5th percentile of its month
    assert np.allclose(X[~jan, k], p.loc[~jan, "raw_ols_1y_d"], atol=1e-6) or X[~jan, k].max() <= 1.5
    monkeypatch.setattr(config, "BETA_INPUT", "rank")
    Xr, _ = design(p)
    assert np.allclose(Xr[:, k], p["ols_1y_d"], atol=1e-6)
