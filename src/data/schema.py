"""Canonical tables (layer 2): the same columns for every market.

Both loaders (WRDS for the US, Bloomberg for Japan) must produce exactly these tables. Everything
downstream (features, models, evaluation) reads only these, so it never needs to know the source.

Conventions
- sec_id: "US_<permno>" or "JP_<Bloomberg FIGI>". Permanent; survives ticker changes.
- month_end: calendar month-end timestamp (e.g. 2020-03-31), never the last trading day.
- date: trading date (daily tables).
- Money: millions of local currency (USD or JPY) for market cap, traded value and accounting items.
- Returns: simple returns in decimals (0.01 = 1%), including dividends.
"""
from __future__ import annotations

import pandas as pd

# table -> (key columns, {column: kind}); kind in {"str", "date", "float", "bool"}
TABLES: dict[str, tuple[list[str], dict[str, str]]] = {
    "securities": (["sec_id"], {
        "sec_id": "str", "source_id": "str", "name": "str", "status": "str",
        "industry": "str", "sector": "str", "ipo_date": "date",
    }),
    "universe": (["sec_id", "month_end"], {
        "sec_id": "str", "month_end": "date", "exchange": "str", "industry": "str",
    }),
    "daily_returns": (["sec_id", "date"], {
        "sec_id": "str", "date": "date", "ret": "float",
    }),
    "monthly": (["sec_id", "month_end"], {
        "sec_id": "str", "month_end": "date",
        "ret": "float",        # monthly total return
        "px_close": "float",   # adjusted price level at month end (US: |prc|/cfacpr; JP: total-return index)
        "px_high": "float",    # highest daily adjusted level within the month (same units as px_close)
        "mcap": "float",       # market cap at month end, millions
        "dvol": "float",       # traded value over the month, millions
    }),
    "fundamentals": (["sec_id", "period_end"], {
        "sec_id": "str", "period_end": "date", "available_date": "date",
        # accounting items, Compustat names (see config.ACCOUNTING_COLS); checked separately
    }),
    "market_daily": (["date"], {
        "date": "date", "mkt": "float", "rf": "float",
    }),
    "macro_monthly": (["month_end"], {
        "month_end": "date", "dfy": "float", "rf": "float", "mkt": "float",
    }),
    "factors_daily": (["date"], {"date": "date", "mktrf": "float", "smb": "float", "hml": "float"}),
    "factors_monthly": (["month_end"], {"month_end": "date", "mktrf": "float", "smb": "float", "hml": "float"}),
}

OPTIONAL_TABLES = {"factors_daily", "factors_monthly"}   # Japan factors depend on a public download


class SchemaError(ValueError):
    pass


def validate(df: pd.DataFrame, table: str, extra_cols: list[str] | None = None) -> pd.DataFrame:
    """Check a canonical table; raise SchemaError with a clear message, else return df unchanged."""
    keys, cols = TABLES[table]
    need = list(cols) + list(extra_cols or [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SchemaError(f"{table}: missing columns {missing}")
    if df.empty:
        raise SchemaError(f"{table}: no rows")
    for c, kind in cols.items():
        s = df[c]
        if kind == "date" and not pd.api.types.is_datetime64_any_dtype(s):
            raise SchemaError(f"{table}.{c}: expected datetime, got {s.dtype}")
        if kind == "float" and not pd.api.types.is_float_dtype(s):
            raise SchemaError(f"{table}.{c}: expected float, got {s.dtype}")
    for c in ("month_end", "available_date"):
        if c in df.columns:
            d = df[c].dropna()
            if not (d == d + pd.offsets.MonthEnd(0)).all():
                raise SchemaError(f"{table}.{c}: not all calendar month-ends")
    dup = df.duplicated(keys).sum()
    if dup:
        raise SchemaError(f"{table}: {dup} duplicate rows on key {keys}")
    if table == "fundamentals":
        if not (df["available_date"] > df["period_end"]).all():
            raise SchemaError("fundamentals: available_date must be after period_end (look-ahead)")
    for c in ("ret", "mkt"):
        # -100% is allowed: CRSP records total-loss delisting returns (see D16)
        if c in df.columns and (df[c].dropna() < -1).any():
            raise SchemaError(f"{table}.{c}: returns below -100%")
    return df


def month_end(s: pd.Series) -> pd.Series:
    """Normalise any date to its calendar month-end (2020-03-30 -> 2020-03-31)."""
    return pd.to_datetime(s).dt.normalize() + pd.offsets.MonthEnd(0)
