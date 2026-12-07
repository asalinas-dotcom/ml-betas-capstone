"""Tests for the data layer. Run: python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

import config
from src.data import load_bloomberg as lb
from src.data import load_wrds as lw
from src.data import market as mk
from src.data.clean import clean_daily_returns
from src.data.schema import SchemaError, validate

D = pd.Timestamp


# ----------------------------------------------------------------------------- schema
def test_schema_rejects_duplicates_and_non_month_ends_and_lookahead():
    good = pd.DataFrame({"sec_id": ["a"], "month_end": [D("2020-01-31")], "exchange": ["X"], "industry": ["1"]})
    validate(good, "universe")
    with pytest.raises(SchemaError, match="duplicate"):
        validate(pd.concat([good, good]), "universe")
    with pytest.raises(SchemaError, match="month-ends"):
        validate(good.assign(month_end=[D("2020-01-30")]), "universe")
    f = pd.DataFrame({"sec_id": ["a"], "period_end": [D("2020-03-31")], "available_date": [D("2020-03-31")]})
    with pytest.raises(SchemaError, match="look-ahead"):
        validate(f, "fundamentals")
    r = pd.DataFrame({"sec_id": ["a", "a"], "date": [D("2000-01-03"), D("2000-01-04")], "ret": [0.01, -1.0]})
    validate(r, "daily_returns")                                    # total loss is allowed
    with pytest.raises(SchemaError, match="below -100%"):
        validate(r.assign(ret=[0.01, -1.5]), "daily_returns")


# ----------------------------------------------------------------------------- CRSP delisting
def test_delisting_combines_appends_and_fills_missing():
    ret = pd.DataFrame({"permno": [1, 1, 2], "date": [D("2000-01-03"), D("2000-01-04"), D("2000-01-03")],
                        "ret": [0.01, np.nan, 0.02]})
    dl = pd.DataFrame({"permno": [1, 2, 3], "dlstdt": [D("2000-01-04"), D("2000-01-05"), D("2000-01-05")],
                       "dlstcd": [100, 552, 231], "dlret": [-0.5, np.nan, np.nan]})
    out = lw.apply_delisting(ret, dl, "date").set_index(["permno", "date"])["ret"]
    assert out[(1, D("2000-01-04"))] == pytest.approx(-0.5)                 # ret missing -> dlret
    assert out[(2, D("2000-01-05"))] == pytest.approx(config.DELIST_MISSING_PERF_RET)  # perf code, no dlret
    assert out[(3, D("2000-01-05"))] == pytest.approx(0.0)                  # other code, no dlret
    both = lw.apply_delisting(ret.assign(ret=[0.01, 0.10, 0.02]), dl.iloc[:1], "date")
    v = both.set_index(["permno", "date"])["ret"][(1, D("2000-01-04"))]
    assert v == pytest.approx(1.10 * 0.5 - 1)


# ----------------------------------------------------------------------------- market
def test_value_weighted_market_uses_lagged_caps_with_drift():
    daily = pd.DataFrame({"sec_id": ["a", "b", "a", "b"],
                          "date": [D("2000-02-01"), D("2000-02-01"), D("2000-02-02"), D("2000-02-02")],
                          "ret": [0.10, 0.00, 0.00, 0.10]})
    mcap = pd.DataFrame({"sec_id": ["a", "b"], "month_end": [D("2000-01-31")] * 2, "mcap": [100.0, 100.0]})
    uni = mcap[["sec_id", "month_end"]]
    m = mk.value_weighted_market(daily, mcap, uni)
    assert m[D("2000-02-01")] == pytest.approx(0.05)
    # day 2: a has drifted to 110, b is 100 -> weight of b = 100/210
    assert m[D("2000-02-02")] == pytest.approx(0.10 * 100 / 210)


def test_rf_from_yield_uses_previous_yield_and_calendar_days():
    dates = pd.DatetimeIndex([D("2020-01-03"), D("2020-01-06")])
    y = pd.Series([3.65, 10.0], index=dates)
    rf = mk.rf_daily_from_yield(dates, y)
    assert np.isnan(rf.iloc[0]) and rf.iloc[1] == pytest.approx(0.0365 * 3 / 365)


def test_fx_conversion_of_factors():
    idx = pd.DatetimeIndex([D("2020-01-31"), D("2020-02-29")])
    f = pd.DataFrame({"mktrf": [0.0, 0.02], "smb": [0.0, 0.01], "hml": [0.0, 0.0], "rf": [0.0, 0.001]}, index=idx)
    fx = pd.Series([100.0, 110.0], index=idx)                    # yen per dollar, +10%
    out = mk.factors_usd_to_local(f, fx, pd.Series([0.0, 0.0005], index=idx))
    assert out.loc[idx[1], "mktrf"] == pytest.approx(1.021 * 1.10 - 1 - 0.0005)
    assert out.loc[idx[1], "smb"] == pytest.approx(0.011)


# ----------------------------------------------------------------------------- cleaning
def test_cleaning_removes_spike_and_caps_jump():
    d = pd.DataFrame({"sec_id": ["a"] * 4 + ["b"] * 2,
                      "date": list(pd.bdate_range("2000-01-03", periods=4)) + list(pd.bdate_range("2000-01-03", periods=2)),
                      "ret": [0.01, 9.0, -0.9, 0.02, 0.01, 4.0]})
    out, rep = clean_daily_returns(d)
    a = out[out.sec_id == "a"]["ret"].tolist()
    assert len(a) == 3 and a[1] == pytest.approx(10 * 0.1 - 1)    # spike day gone, next day combined
    assert len(out[out.sec_id == "b"]) == 1                         # +400% jump set missing
    assert set(rep["rule"]) == {"spike_dropped", "reversal_combined", "jump_set_missing"}


# ----------------------------------------------------------------------------- Bloomberg readers
def _xlsx(tmp_path, name, rows):
    wb = Workbook()
    for r in rows:
        wb.active.append(r)
    p = tmp_path / name
    wb.save(p)
    return p


def test_read_pairs_stops_at_errors(tmp_path):
    p = _xlsx(tmp_path, "pairs.xlsx", [["1111 JT Equity", None, "2222 JT Equity", None],
                                       [D("2020-01-06"), 100.0, "#N/A N/A", None],
                                       [D("2020-01-07"), 101.0, None, None]])
    out = lb.read_pairs(p)
    assert list(out["ticker"].unique()) == ["1111 JT"] and len(out) == 2


def test_read_fundamentals_blocks(tmp_path):
    fields = ["F1", "F2"]
    p = _xlsx(tmp_path, "fund.xlsx", [["1111 JT Equity", D("2019-03-31"), 5.0, "#N/A N/A"],
                                      [None, D("2020-03-31"), 6.0, 1.0],
                                      ["2222 JT Equity", "#N/A Invalid Security"]])
    out = lb.read_fundamentals(p, fields)
    assert len(out) == 2 and out["F2"].isna().iloc[0] and out["F1"].iloc[1] == 6.0


# ----------------------------------------------------------------------------- WRDS loader end to end
def test_wrds_build_on_synthetic_extracts(tmp_path, monkeypatch):
    raw, canon = tmp_path / "wrds", tmp_path / "canon"
    (raw / "dsf").mkdir(parents=True)
    monkeypatch.setattr(config, "RAW_WRDS", raw)
    monkeypatch.setattr(config, "CANON", canon)
    monkeypatch.setattr(config, "RAW_PUBLIC", tmp_path / "public")
    monkeypatch.setitem(config.SAMPLE, "us", {"data_start": "2000-01-01", "data_end": "2000-03-31",
                                              "universe_start": "2000-01-31", "universe_end": "2000-03-31"})
    days = pd.bdate_range("2000-01-03", "2000-03-31")
    me = pd.DatetimeIndex([D("2000-01-31"), D("2000-02-29"), D("2000-03-31")])
    pd.DataFrame({"permno": [10, 20, 30], "namedt": [D("1990-01-01")] * 3, "nameendt": [pd.NaT] * 3,
                  "shrcd": [10, 11, 73], "exchcd": [1, 3, 1], "siccd": [2000, 3570, 6798],
                  "ticker": ["AA", "BB", "CC"], "comnam": ["A", "B", "C"],
                  "cusip": ["11111110", "22222220", "33333330"],
                  "ncusip": ["11111110", "22222220", "33333330"]}).to_parquet(raw / "msenames.parquet")
    msf = pd.DataFrame([(p, d, 0.01, 0.01, -20.0 if p == 10 else 30.0, 1000.0, 1.0)
                        for p in (10, 20, 30) for d in me],
                       columns=["permno", "date", "ret", "retx", "prc", "shrout", "cfacpr"])
    msf.to_parquet(raw / "msf.parquet")
    dsf = pd.DataFrame([(p, d, 0.001, 20.0, 500.0, 1000.0, 1.0) for p in (10, 20, 30) for d in days],
                       columns=["permno", "date", "ret", "prc", "vol", "shrout", "cfacpr"])
    dsf.to_parquet(raw / "dsf" / "dsf_2000.parquet")
    empty_dl = pd.DataFrame({"permno": [20], "dlstdt": [D("2000-03-31")], "dlstcd": [100], "dlret": [0.0]})
    empty_dl.to_parquet(raw / "dsedelist.parquet")
    empty_dl.to_parquet(raw / "msedelist.parquet")
    pd.DataFrame({"date": days, "vwretd": 0.001, "ewretd": 0.001}).to_parquet(raw / "dsi.parquet")
    items = {c: 1.0 for c in config.COMPUSTAT_ITEMS}
    pd.DataFrame([{"gvkey": "001", "datadate": D("1999-12-31"), "fyear": 1999, "fyr": 12, "cusip": "111111109",
                   "tic": "AA", "conm": "A", **items}]).to_parquet(raw / "funda.parquet")
    pd.DataFrame({"gvkey": ["001"], "permno": [10], "linktype": ["LC"], "linkprim": ["P"],
                  "linkdt": [D("1990-01-01")], "linkenddt": [pd.NaT]}).to_parquet(raw / "ccmlink.parquet")
    pd.DataFrame({"date": days, "mktrf": 0.001, "smb": 0.0, "hml": 0.0, "rf": 0.0001}).to_parquet(raw / "ff3_daily.parquet")
    pd.DataFrame({"date": me, "mktrf": 0.01, "smb": 0.0, "hml": 0.0, "rf": 0.001}).to_parquet(raw / "ff3_monthly.parquet")

    lw.build("us")
    uni = pd.read_parquet(canon / "us" / "universe.parquet")
    assert set(uni["sec_id"]) == {"US_10", "US_20"}               # share code 73 excluded
    mon = pd.read_parquet(canon / "us" / "monthly.parquet")
    assert mon.loc[mon.sec_id == "US_10", "mcap"].iloc[0] == pytest.approx(20.0)   # |prc| x shrout/1000
    f = pd.read_parquet(canon / "us" / "fundamentals.parquet")
    assert f["available_date"].iloc[0] == D("2000-04-30")          # Dec FYE + 4 months
    assert list(f["sec_id"]) == ["US_10"]                          # linked with CCM

    (raw / "ccmlink.parquet").unlink()                             # no CCM licence -> CUSIP link
    lw.build("us")
    f2 = pd.read_parquet(canon / "us" / "fundamentals.parquet")
    assert list(f2["sec_id"]) == ["US_10"] and f2["at"].iloc[0] == 1.0
