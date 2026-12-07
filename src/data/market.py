"""Market-level series shared by both loaders: market return, risk-free rate, default spread, factors."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config
from src.data.schema import month_end

log = logging.getLogger(__name__)


def value_weighted_market(daily: pd.DataFrame, mcap: pd.DataFrame, universe: pd.DataFrame) -> pd.Series:
    """Daily value-weighted return of the universe.

    Weights on day t of month m: market cap at the end of month m-1 for stocks in the universe at
    m-1, drifted with each stock's returns from the start of month m up to day t-1 (buy-and-hold).
    Uses only information available before day t.
    """
    d = daily[["sec_id", "date", "ret"]].copy()
    d["prev_me"] = month_end(d["date"]) - pd.offsets.MonthEnd(1)
    base = mcap.rename(columns={"month_end": "prev_me", "mcap": "w0"})[["sec_id", "prev_me", "w0"]]
    members = universe[["sec_id", "month_end"]].rename(columns={"month_end": "prev_me"})
    base = base.merge(members, on=["sec_id", "prev_me"], how="inner")
    d = d.merge(base, on=["sec_id", "prev_me"], how="inner")
    d = d[(d["w0"] > 0) & d["ret"].notna()].sort_values(["sec_id", "date"])
    gross = (1.0 + d["ret"]).groupby([d["sec_id"], d["prev_me"]]).cumprod()
    d["w"] = d["w0"] * (gross / (1.0 + d["ret"]))          # drift up to t-1
    num = (d["w"] * d["ret"]).groupby(d["date"]).sum()
    den = d["w"].groupby(d["date"]).sum()
    return (num / den).rename("mkt")


def rf_daily_from_yield(trading_dates: pd.DatetimeIndex, yld: pd.Series, backfill: bool = False) -> pd.Series:
    """Annual yield in percent -> return per trading day: y(t-1)/100 x calendar days since t-1 / 365."""
    y = yld.sort_index().reindex(trading_dates.union(yld.index)).ffill()
    if backfill:
        y = y.bfill()
    y = y.reindex(trading_dates)
    days = pd.Series(trading_dates, index=trading_dates).diff().dt.days
    rf = y.shift(1) / 100.0 * days / 365.0
    return rf.rename("rf")


def compound_monthly(daily: pd.Series) -> pd.Series:
    """Daily returns indexed by date -> monthly returns indexed by calendar month-end."""
    g = (1.0 + daily).groupby(month_end(pd.Series(daily.index, index=daily.index))).prod() - 1.0
    g.index.name = "month_end"
    return g


def dfy_monthly() -> pd.Series:
    """Paper: default spread = Moody's Baa minus Aaa yield (decimal), monthly, from FRED."""
    try:
        baa = pd.read_parquet(config.RAW_PUBLIC / "fred_BAA.parquet").set_index("date")["value"]
        aaa = pd.read_parquet(config.RAW_PUBLIC / "fred_AAA.parquet").set_index("date")["value"]
    except FileNotFoundError:
        log.warning("FRED files missing: run scripts/02_download_public.py. DFY left empty.")
        return pd.Series(dtype=float, name="dfy")
    s = ((baa - aaa) / 100.0).dropna()
    s.index = month_end(pd.Series(s.index, index=s.index)).values
    s.index.name = "month_end"
    return s.rename("dfy")


def factors_usd_to_local(f: pd.DataFrame, fx: pd.Series, rf_local: pd.Series) -> pd.DataFrame:
    """Convert Ken French factors in USD to local currency.

    fx: local currency per USD (e.g. USDJPY), aligned to f's dates; its return is the gain of a USD
    asset measured in local currency. Market: (1 + Mkt_usd)(1 + fx) - 1 minus the local risk-free.
    Long-short factors: (r_long - r_short)(1 + fx).
    """
    fx_ret = fx.pct_change(fill_method=None).reindex(f.index)
    mkt_usd = f["mktrf"] + f["rf"]
    out = pd.DataFrame(index=f.index)
    out["mktrf"] = (1 + mkt_usd) * (1 + fx_ret) - 1 - rf_local.reindex(f.index)
    for c in [c for c in ("smb", "hml", "rmw", "cma") if c in f.columns]:
        out[c] = f[c] * (1 + fx_ret)
    return out.dropna(subset=["mktrf"])
