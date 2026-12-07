"""Tests for the feature builder, including the look-ahead checks. Run: scripts/01_run_tests.py"""
import numpy as np
import pandas as pd
import pytest

import config
from src.data.io import write_table
from src.features import build as fb
from src.features import grid as gr
from src.features.transform import impute, winsorize_rank

D = pd.Timestamp
CUT = D("1996-06-30")


# ----------------------------------------------------------------------------- building blocks
def test_window_and_forward_sums():
    a = np.arange(1, 7, dtype=float)[:, None]          # months 1..6
    assert gr.window_sum(a, 3)[5, 0] == 4 + 5 + 6
    f = gr.forward_sum(a, 2)
    assert f[0, 0] == 2 + 3 and np.isnan(f[5, 0]) and np.isnan(f[4, 0])


def test_ols_from_sums_matches_polyfit():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=50), rng.normal(size=50)
    y = 0.3 + 1.7 * x + 0.1 * y
    b = gr.ols_slope(50, x.sum(), y.sum(), (x * x).sum(), (x * y).sum())
    assert b == pytest.approx(np.polyfit(x, y, 1)[0])


def test_rank_maps_into_open_interval_and_keeps_missing():
    df = pd.DataFrame({"month_end": [D("2000-01-31")] * 4, "a": [1.0, 2.0, np.nan, 3.0]})
    r = winsorize_rank(df, ["a"])["a"]
    assert r.isna().sum() == 1 and r.min() > -1 and r.max() < 1 and r.iloc[1] == pytest.approx(0.0)


def test_imputation_recovers_linear_relation():
    rng = np.random.default_rng(1)
    n = 3000
    a = rng.uniform(-1, 1, n)
    df = pd.DataFrame({"month_end": np.repeat(pd.date_range("2000-01-31", periods=3, freq="ME"), n // 3),
                       "a": a, "b": 0.5 * a + rng.normal(0, 0.01, n)})
    truth = df["b"].copy()
    hole = rng.random(n) < 0.1
    df.loc[hole, "b"] = np.nan
    out, n_imp = impute(df, ["a", "b"])
    assert n_imp.sum() == hole.sum()
    assert np.abs(out.loc[hole, "b"].to_numpy() - truth[hole].to_numpy()).max() < 0.05


# ----------------------------------------------------------------------------- synthetic market
def _synthetic_market(seed=0, n=40):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1990-01-01", "1999-12-31")
    rf = 0.0001
    mkt = rng.normal(0.0004, 0.01, len(days))
    betas = rng.uniform(0.5, 1.5, n)
    secs = [f"JP_S{i:02d}" for i in range(n)]
    ret = rf + betas[None, :] * (mkt[:, None] - rf) + rng.normal(0, 0.015, (len(days), n))
    daily = pd.DataFrame({"sec_id": np.tile(secs, len(days)), "date": np.repeat(days, n), "ret": ret.ravel()})
    md = pd.DataFrame({"date": days, "mkt": mkt, "rf": rf})
    me = days.to_period("M").to_timestamp("M")
    lvl = np.cumprod(1 + ret, axis=0)
    wide = pd.DataFrame(lvl, index=days, columns=secs)
    close = wide.groupby(me).last()
    monthly = close.pct_change().stack(future_stack=True).rename("ret").reset_index()
    monthly.columns = ["month_end", "sec_id", "ret"]
    monthly["px_close"] = close.stack(future_stack=True).values
    monthly["px_high"] = wide.groupby(me).max().stack(future_stack=True).values
    monthly["mcap"] = 1000.0 * monthly["px_close"] * (1 + np.arange(len(monthly)) % 7)
    monthly["dvol"] = 50.0 + rng.uniform(0, 10, len(monthly))
    monthly = monthly.astype({"ret": float})
    years = range(1989, 2000)
    fund = pd.DataFrame([dict(sec_id=s, period_end=D(f"{y}-12-31"), at=100.0 + y - 1989 + k, sale=80.0 + k,
                              ceq=40.0, pstk=0.0, mib=1.0, txditc=0.0, ni=5.0 + k / 10, ib=5.0, gp=30.0,
                              cogs=50.0, xsga=10.0, xrd=1.0, xad=0.0, oiadp=12.0, dp=3.0, dvc=1.0,
                              ppent=30.0 + y - 1989, act=40.0, che=5.0, lct=20.0, dlc=2.0, dltt=10.0,
                              txp=1.0, lt=60.0)
                         for k, s in enumerate(secs) for y in years])
    fund["available_date"] = fund["period_end"] + pd.offsets.MonthEnd(4)
    months = pd.date_range("1990-01-31", "1999-12-31", freq="ME")
    uni = pd.DataFrame([(s, m) for s in secs for m in months], columns=["sec_id", "month_end"])
    uni["exchange"], uni["industry"] = "TSE", np.where(uni["sec_id"].str[-1].astype(int) % 2, "A", "B")
    sec = pd.DataFrame({"sec_id": secs, "source_id": secs, "name": secs, "status": "ACTV",
                        "industry": "A", "sector": "X", "ipo_date": D("1980-01-01")})
    mm = pd.DataFrame({"month_end": months, "dfy": 0.01, "rf": (1 + rf) ** 21 - 1})
    mm["mkt"] = md.set_index("date")["mkt"].add(1).groupby(md["date"].dt.to_period("M").dt.to_timestamp("M").values).prod().sub(1).reindex(months).values
    fac = pd.DataFrame({"date": days, "mktrf": mkt - rf, "smb": rng.normal(0, 0.005, len(days)),
                        "hml": rng.normal(0, 0.005, len(days))})
    return dict(securities=sec, universe=uni, monthly=monthly, fundamentals=fund, daily_returns=daily,
                market_daily=md, macro_monthly=mm, factors_daily=fac), betas, secs


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CANON", tmp_path / "canon")
    monkeypatch.setattr(config, "FEATURES", tmp_path / "features")
    monkeypatch.setitem(config.SAMPLE, "jp", {"data_start": "1990-01-01", "data_end": "1999-12-31",
                                              "universe_start": "1990-01-31", "universe_end": "1998-12-31"})
    monkeypatch.setitem(config.PANEL_START, "jp", "1993-01-31")
    monkeypatch.setattr(config, "IMPUTE_MIN_COMPLETE", 10)


def _write(tables):
    for name, df in tables.items():
        write_table(df, "jp", name)


def test_synthetic_build_recovers_true_betas(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    tables, betas, secs = _synthetic_market()
    _write(tables)
    p = fb.build("jp")
    assert p["month_end"].min() == D("1995-01-31")      # first month with 60 monthly returns (data start Feb 1990)
    assert p["has_target"].equals(p["y"].notna())
    truth = p["sec_id"].map(dict(zip(secs, betas)))
    got = p.dropna(subset=["y"])
    assert np.corrcoef(got["y"], truth[got.index])[0, 1] > 0.9          # realized beta tracks the true beta
    assert np.corrcoef(p["raw_ols_1y_d"], truth)[0, 1] > 0.9           # so does the 1-year historical beta
    assert (p["target_end"] == p["month_end"] + pd.offsets.MonthEnd(12)).all()
    assert p[config.RANKED].notna().all().all()                         # complete after imputation
    assert (p[config.RANKED].abs() <= 1).all().all()
    # IVOL: idiosyncratic volatility is 1.5% a day in the simulation -> log(0.015)
    assert p["raw_ivol"].median() == pytest.approx(np.log(0.015), abs=0.05)


def _perturb_after_cut(tables):
    """Change every input that becomes known after CUT."""
    t = {k: v.copy() for k, v in tables.items()}
    d = t["daily_returns"]
    d.loc[d["date"] > CUT, "ret"] *= -3.0
    m = t["monthly"]
    late = m["month_end"] > CUT
    for c in ("ret", "mcap", "dvol", "px_close", "px_high"):
        m.loc[late, c] = m.loc[late, c].abs() * 7.0 + 1.0
    f = t["fundamentals"]
    later = f["available_date"] > CUT
    for c in ("at", "sale", "ib", "ceq", "gp", "ppent"):
        f.loc[later, c] *= 5.0
    md = t["market_daily"]
    md.loc[md["date"] > CUT, "mkt"] *= -2.0
    return t


def _features_up_to_cut(p):
    cols = config.RANKED + ["dfy"] + [c for c in p.columns if c.startswith("raw_")]
    return p[p["month_end"] <= CUT].set_index(["sec_id", "month_end"])[cols].sort_index()


def _lookahead_difference(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    tables, _, _ = _synthetic_market(seed=3)
    _write(tables)
    a = fb.build("jp")
    _write(_perturb_after_cut(tables))
    b = fb.build("jp")
    fa, fb_ = _features_up_to_cut(a), _features_up_to_cut(b)
    assert fa.index.equals(fb_.index)
    diff = (fa - fb_).abs().max().max()
    # targets whose whole window ends by CUT must not move either
    ta = a[a["target_end"] <= CUT].set_index(["sec_id", "month_end"])["y"].sort_index()
    tb = b[b["target_end"] <= CUT].set_index(["sec_id", "month_end"])["y"].sort_index()
    return diff, (ta - tb).abs().max()


def test_no_lookahead_in_features_or_targets(tmp_path, monkeypatch):
    diff, tdiff = _lookahead_difference(tmp_path, monkeypatch)
    assert diff == pytest.approx(0.0, abs=1e-12)
    assert tdiff == pytest.approx(0.0, abs=1e-12)


def test_deliberate_leak_is_caught(tmp_path, monkeypatch):
    """Plant a leak: momentum computed from the NEXT 12 months. The check above must flag it."""
    def leaky(logx, avail, first_lag, last_lag):
        s = gr.forward_sum(logx, last_lag - first_lag + 1)
        return np.expm1(s)
    monkeypatch.setattr(fb, "_cum_excess", leaky)
    diff, _ = _lookahead_difference(tmp_path, monkeypatch)
    assert diff > 1e-6


def test_fiscal_year_used_only_after_available_date(tmp_path, monkeypatch):
    """Total assets jump in FY1994 (period end Dec 1994, available Apr 1995): the AT rank of the
    firm with the jump must change in April 1995, not before."""
    _setup(tmp_path, monkeypatch)
    tables, _, secs = _synthetic_market(seed=5)
    f = tables["fundamentals"]
    f.loc[(f["sec_id"] == secs[0]) & (f["period_end"] == D("1994-12-31")), "at"] = 1e6
    _write(tables)
    p = fb.build("jp").set_index(["sec_id", "month_end"])["at"]
    s0 = p.loc[secs[0]]
    assert s0[D("1995-03-31")] < s0[D("1995-04-30")] and s0[D("1995-04-30")] == s0.max()
