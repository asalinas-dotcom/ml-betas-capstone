"""Unified clean dataset: both markets in six CSV files, with a 'market' column.

This is the dataset that is submitted with the project and that every later step reads, so the
grader can run the methodology from these files alone. Files (in config.CLEAN):

  stocks.csv            one row per stock
  stock_months.csv      one row per stock-month: universe flag, returns, prices, size, volume
  fundamentals.csv      one row per stock and fiscal year, with the date it becomes usable
  daily_returns.csv.gz  one row per stock-day (compressed: tens of millions of rows)
  market_daily.csv      one row per market-day: market return, risk-free rate, factors
  market_monthly.csv    one row per market-month: market, risk-free, default spread, factors

Too large for Excel (more than 1,048,576 rows); read them with pandas.
"""
from __future__ import annotations

import logging

import pandas as pd

import config
from src.data.io import read_table, table_path

log = logging.getLogger(__name__)
_FLOAT_FMT = "%.8g"


def _markets() -> list[str]:
    return [m for m in ("us", "jp") if table_path(m, "securities").exists()]


def _both(build) -> pd.DataFrame:
    parts = []
    for m in _markets():
        df = build(m)
        df.insert(0, "market", m.upper())
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def _stocks(m):
    s = read_table(m, "securities").rename(columns={"ipo_date": "first_listed"})
    return s[["sec_id", "source_id", "name", "status", "industry", "sector", "first_listed"]]


def _stock_months(m):
    mon = read_table(m, "monthly")
    uni = read_table(m, "universe").assign(in_universe=1)
    out = mon.merge(uni, on=["sec_id", "month_end"], how="outer")
    out["in_universe"] = out["in_universe"].fillna(0).astype(int)
    return out[["sec_id", "month_end", "in_universe", "exchange", "industry",
                "ret", "px_close", "px_high", "mcap", "dvol"]].sort_values(["sec_id", "month_end"])


def _fundamentals(m):
    f = read_table(m, "fundamentals")
    cols = ["sec_id", "period_end", "available_date"] + [c for c in config.COMPUSTAT_ITEMS]
    return f.reindex(columns=cols).sort_values(["sec_id", "period_end"])


def _market_daily(m):
    md = read_table(m, "market_daily")
    if table_path(m, "factors_daily").exists():
        md = md.merge(read_table(m, "factors_daily"), on="date", how="left")
    return md.reindex(columns=["date", "mkt", "rf", "mktrf", "smb", "hml", "mkt_topix"])


def _market_monthly(m):
    mm = read_table(m, "macro_monthly")
    if table_path(m, "factors_monthly").exists():
        mm = mm.merge(read_table(m, "factors_monthly"), on="month_end", how="left")
    return mm.reindex(columns=["month_end", "mkt", "rf", "dfy", "mktrf", "smb", "hml", "rmw", "cma"])


def export() -> dict[str, int]:
    config.CLEAN.mkdir(parents=True, exist_ok=True)
    jobs = {"stocks.csv": _stocks, "stock_months.csv": _stock_months, "fundamentals.csv": _fundamentals,
            "market_daily.csv": _market_daily, "market_monthly.csv": _market_monthly}
    sizes = {}
    for name, build in jobs.items():
        df = _both(build)
        df.to_csv(config.CLEAN / name, index=False, float_format=_FLOAT_FMT, date_format="%Y-%m-%d")
        sizes[name] = len(df)
        log.info("wrote %s: %s rows", name, f"{len(df):,}")
    # daily returns: one market at a time, appended, to keep memory down
    path = config.CLEAN / "daily_returns.csv.gz"
    path.unlink(missing_ok=True)
    n = 0
    for i, m in enumerate(_markets()):
        d = read_table(m, "daily_returns")
        d.insert(0, "market", m.upper())
        d.to_csv(path, mode="a", header=(i == 0), index=False, float_format=_FLOAT_FMT,
                 date_format="%Y-%m-%d", compression={"method": "gzip", "compresslevel": 6})
        n += len(d)
    sizes["daily_returns.csv.gz"] = n
    log.info("wrote daily_returns.csv.gz: %s rows", f"{n:,}")
    return sizes


_DATES = {"stocks.csv": ["first_listed"], "stock_months.csv": ["month_end"],
          "fundamentals.csv": ["period_end", "available_date"], "daily_returns.csv.gz": ["date"],
          "market_daily.csv": ["date"], "market_monthly.csv": ["month_end"]}


def read(name: str, market: str | None = None, **kw) -> pd.DataFrame:
    """Read one unified file, optionally one market ('US' or 'JP'). name e.g. 'stock_months'."""
    fname = next(f for f in _DATES if f.split(".")[0] == name)
    df = pd.read_csv(config.CLEAN / fname, parse_dates=_DATES[fname],
                     dtype={"market": "category", "sec_id": "category"}, **kw)
    if market:
        df = df[df["market"] == market.upper()].reset_index(drop=True)
    return df
