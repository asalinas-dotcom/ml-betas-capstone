"""Benchmarks on the synthetic market: sensible values and no look-ahead."""
import numpy as np
import pandas as pd

import config
from src.features import build as fb
from src.models import benchmarks as bm
from tests.test_features import CUT, _perturb_after_cut, _setup, _synthetic_market, _write


def _build_all(tables):
    _write(tables)
    fb.build("jp")
    return bm.build("jp")


def test_benchmarks_track_true_betas(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "FORECASTS", tmp_path / "forecasts")
    tables, betas, secs = _synthetic_market(seed=7)
    res = _build_all(tables)
    truth = dict(zip(secs, betas))
    for name, f in res.items():
        f = f.dropna(subset=["beta_hat"])
        assert len(f) > 0, name
        if name == "fama_french":          # portfolio betas: few stocks per portfolio here
            continue
        c = np.corrcoef(f["beta_hat"], f["sec_id"].map(truth))[0, 1]
        assert c > 0.8, (name, c)
    v = res["vasicek"].merge(res["ols_1y_d"], on=["sec_id", "month_end"], suffixes=("_v", "_o"))
    mean = v.groupby("month_end")["beta_hat_o"].transform("mean")
    assert (v["beta_hat_v"] - mean).abs().mean() < (v["beta_hat_o"] - mean).abs().mean()   # shrunk


def test_benchmarks_do_not_look_ahead(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "FORECASTS", tmp_path / "forecasts")
    tables, _, _ = _synthetic_market(seed=8)
    a = _build_all(tables)
    b = _build_all(_perturb_after_cut(tables))
    for name in bm.BENCHMARKS:
        fa = a[name][a[name]["month_end"] <= CUT].set_index(["sec_id", "month_end"])["beta_hat"].sort_index()
        fb_ = b[name][b[name]["month_end"] <= CUT].set_index(["sec_id", "month_end"])["beta_hat"].sort_index()
        assert np.nanmax(np.abs(fa.to_numpy() - fb_.to_numpy())) < 1e-10, name
