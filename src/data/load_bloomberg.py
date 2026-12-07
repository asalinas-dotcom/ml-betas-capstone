"""Layer 1 -> 2, Japan: turn the Bloomberg Excel files into the canonical tables.

The Excel layouts come from our download templates:
- "pair" sheets (daily total return, monthly market cap and turnover): row 1 holds one ticker every
  2 columns; under each ticker, a date column and a value column.
- memberships.xlsx: one sheet per market and decade; row 1 holds a month-end date every 3 columns,
  with that month's member tickers underneath.
- fundamentals: a block of rows per stock; column A has the ticker on the block's first row,
  column B the fiscal period-end date, then one column per field in config.BBG_FUND_FIELDS order.
Bloomberg error strings ("#N/A N/A", "#N/A Requesting Data...") are treated as missing.

Run:  scripts/03_build_japan.py
"""
from __future__ import annotations

import datetime as dt
import glob
import logging

import numpy as np
import pandas as pd
from python_calamine import CalamineWorkbook

import config
from src.data import market as mk
from src.data.clean import clean_daily_returns
from src.data.io import write_table
from src.data.schema import month_end

log = logging.getLogger(__name__)
_EPOCH = dt.date(1899, 12, 30)


# ----------------------------------------------------------------------------- Excel readers
def _rows(path, sheet: str | None = None) -> list[list]:
    wb = CalamineWorkbook.from_path(str(path))
    return wb.get_sheet_by_name(sheet or wb.sheet_names[0]).to_python()


def _to_date(v):
    """Excel serial, date or datetime -> date; anything else -> None."""
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    if isinstance(v, (int, float)) and 1 < v < 100000:
        return _EPOCH + dt.timedelta(days=int(v))
    return None


def _clean_ticker(t: str) -> str:
    t = t.strip()
    return t[:-7] if t.endswith(" Equity") else t


def read_pairs(path) -> pd.DataFrame:
    """Pair sheet -> long (ticker, date, value)."""
    rows = _rows(path)
    header = rows[0]
    tickers, dates, values = [], [], []
    for c in range(0, len(header), 2):
        t = header[c]
        if not isinstance(t, str) or not t.strip():
            continue
        t = _clean_ticker(t)
        for r in rows[1:]:
            if c >= len(r):
                break
            d = _to_date(r[c])
            if d is None:
                break                      # empty cell or Bloomberg error: end of this series
            v = r[c + 1] if c + 1 < len(r) else None
            if isinstance(v, (int, float)):
                tickers.append(t)
                dates.append(d)
                values.append(float(v))
    out = pd.DataFrame({"ticker": tickers, "date": pd.to_datetime(dates), "value": values})
    return out


def read_memberships(path, prefix: str) -> pd.DataFrame:
    wb = CalamineWorkbook.from_path(str(path))
    frames = []
    for sheet in [s for s in wb.sheet_names if s.startswith(prefix)]:
        rows = wb.get_sheet_by_name(sheet).to_python()
        header = rows[0]
        for c in range(0, len(header), 3):
            if header[c] in ("", None):
                continue
            me = pd.Timestamp(str(header[c]).split(".")[0]) + pd.offsets.MonthEnd(0)
            tks = [_clean_ticker(r[c]) for r in rows[1:] if c < len(r) and isinstance(r[c], str) and r[c].strip()]
            frames.append(pd.DataFrame({"ticker": tks, "month_end": me}))
    out = pd.concat(frames, ignore_index=True).drop_duplicates()
    return out


def read_reference(path) -> pd.DataFrame:
    rows = _rows(path)
    df = pd.DataFrame(rows[1:], columns=[str(c) for c in rows[0]])
    df = df.rename(columns={df.columns[0]: "ticker"})
    df = df[df["ticker"].astype(str).str.strip() != ""].copy()
    df["ticker"] = df["ticker"].astype(str).map(_clean_ticker)
    df = df.replace(to_replace=r"^#N/A.*", value=np.nan, regex=True).replace("", np.nan)
    return df


def read_fundamentals(path, fields: list[str]) -> pd.DataFrame:
    rows = _rows(path)
    out, cur = [], None
    for r in rows:
        if r and isinstance(r[0], str) and r[0].strip():
            cur = _clean_ticker(r[0])
        if cur is None or len(r) < 2:
            continue
        d = _to_date(r[1])
        if d is None:
            continue                          # blank row or a Bloomberg error for the whole block
        vals = [float(v) if isinstance(v, (int, float)) else np.nan for v in r[2:2 + len(fields)]]
        vals += [np.nan] * (len(fields) - len(vals))
        out.append([cur, d] + vals)
    df = pd.DataFrame(out, columns=["ticker", "period_end"] + fields)
    df["period_end"] = pd.to_datetime(df["period_end"])
    return df


def read_market_series(path) -> dict[tuple[str, str], pd.Series]:
    """market_series.xlsx: ticker in row 1, field in row 2, label in row 3, then date/value pairs."""
    rows = _rows(path)
    out = {}
    for c in range(0, len(rows[0]), 3):
        t, f = rows[0][c], rows[1][c]
        if not t:
            continue
        pts = [(_to_date(r[c]), r[c + 1]) for r in rows[3:] if c + 1 < len(r)]
        pts = [(d, float(v)) for d, v in pts if d is not None and isinstance(v, (int, float))]
        s = pd.Series([v for _, v in pts], index=pd.to_datetime([d for d, _ in pts]), name=f"{t}|{f}")
        out[(t, f)] = s.sort_index()
    return out


# ----------------------------------------------------------------------------- build
def build(market: str = "jp") -> None:
    files = config.BBG_FILES[market]
    (config.CANON / market).mkdir(parents=True, exist_ok=True)
    raw = config.RAW_BBG
    s = config.SAMPLE[market]
    start, end = pd.Timestamp(s["data_start"]), pd.Timestamp(s["data_end"])

    # securities: one row per ticker in the reference file; sec_id from the permanent FIGI
    ref = read_reference(raw / files["reference"])
    ref["sec_id"] = np.where(ref["ID_BB_GLOBAL"].notna(), "JP_" + ref["ID_BB_GLOBAL"].astype(str),
                             "JP_T_" + ref["ticker"])
    dup = ref["sec_id"].duplicated(keep=False)
    if dup.any():
        log.warning("%d tickers share a FIGI; keeping the first of each", dup.sum())
        ref = ref.drop_duplicates("sec_id")
    tick2id = dict(zip(ref["ticker"], ref["sec_id"]))

    # daily total-return index -> daily returns; also kept for monthly price levels
    tri = pd.concat([read_pairs(p) for p in sorted(glob.glob(str(raw / files["tri_daily"])))],
                    ignore_index=True)
    tri = tri[(tri["value"] > 0) & tri["date"].between(start, end)]
    tri["sec_id"] = tri["ticker"].map(tick2id)
    lost = tri["sec_id"].isna().sum()
    if lost:
        log.warning("%d daily rows have a ticker missing from the reference file; dropped", lost)
    tri = tri.dropna(subset=["sec_id"]).drop_duplicates(["sec_id", "date"]).sort_values(["sec_id", "date"])
    tri["ret"] = tri.groupby("sec_id")["value"].pct_change()
    first_date = tri.groupby("sec_id")["date"].min()
    daily, corrections = clean_daily_returns(tri.dropna(subset=["ret"])[["sec_id", "date", "ret"]])
    corrections.to_csv(config.CANON / market / "_return_corrections.csv", index=False)
    log.info("daily return cleaning: %s", corrections["rule"].value_counts().to_dict())
    del tri

    sec = pd.DataFrame({
        "sec_id": ref["sec_id"], "source_id": ref["ticker"], "name": ref["NAME"].astype(str),
        "status": ref["MARKET_STATUS"].fillna("UNKNOWN").astype(str),
        "industry": ref.get("GICS_INDUSTRY_NAME", pd.Series(index=ref.index, dtype=object)).fillna("Unknown").astype(str),
        "sector": ref.get("GICS_SECTOR_NAME", pd.Series(index=ref.index, dtype=object)).fillna("Unknown").astype(str),
        # CHOICE: first listing date = IPO date where Bloomberg has it, else the first return date
        # (left-censored at 1990), the analogue of the paper's first CRSP appearance.
        "ipo_date": pd.to_datetime(ref["EQY_INIT_PO_DT"], errors="coerce"),
    })
    sec["ipo_date"] = sec["ipo_date"].fillna(sec["sec_id"].map(first_date))
    write_table(sec, market, "securities")

    # universe: month-end TOPIX members
    mem = read_memberships(raw / files["memberships"], files["membership_sheet_prefix"])
    mem["sec_id"] = mem["ticker"].map(tick2id)
    if mem["sec_id"].isna().any():
        log.warning("%d member rows without a reference entry; dropped", mem["sec_id"].isna().sum())
    uni = mem.dropna(subset=["sec_id"]).drop_duplicates(["sec_id", "month_end"])
    uni = uni.merge(sec[["sec_id", "industry"]], on="sec_id", how="left")
    uni["exchange"] = "TSE"
    write_table(uni[["sec_id", "month_end", "exchange", "industry"]], market, "universe")
    write_table(daily, market, "daily_returns")

    # monthly: price levels from the cleaned total-return index (CHOICE: monthly prices were not
    # downloaded, so RELPRC uses the index level; dividends make it drift slightly upward).
    lvl = daily[["sec_id", "date"]].copy()
    lvl["value"] = (1.0 + daily["ret"]).groupby(daily["sec_id"]).cumprod()
    lvl["month_end"] = month_end(lvl["date"])
    g = lvl.groupby(["sec_id", "month_end"])["value"]
    mon = pd.DataFrame({"px_close": g.last(), "px_high": g.max()}).reset_index()
    mon["ret"] = mon.groupby("sec_id")["px_close"].pct_change()
    prev = mon.groupby("sec_id")["month_end"].shift(1)
    mon.loc[prev.notna() & (prev + pd.offsets.MonthEnd(1) != mon["month_end"]), "ret"] = np.nan

    def _monthly_field(fname, col, scale):
        p = read_pairs(raw / files[fname])
        p["sec_id"] = p["ticker"].map(tick2id)
        p["month_end"] = month_end(p["date"])
        p = p.dropna(subset=["sec_id"]).drop_duplicates(["sec_id", "month_end"], keep="last")
        p[col] = p["value"] * scale
        return p[["sec_id", "month_end", col]]

    mon = mon.merge(_monthly_field("mcap_monthly", "mcap", 1.0), on=["sec_id", "month_end"], how="outer")
    mon = mon.merge(_monthly_field("turnover_monthly", "dvol", 1e-6), on=["sec_id", "month_end"], how="left")
    mon = mon[mon["month_end"].between(start, end + pd.offsets.MonthEnd(0))]
    for c in ("ret", "px_close", "px_high", "mcap", "dvol"):
        mon[c] = mon[c].astype(float)
    write_table(mon[["sec_id", "month_end", "ret", "px_close", "px_high", "mcap", "dvol"]], market, "monthly")

    # fundamentals: Compustat names, usable FUND_LAG_MONTHS after the fiscal period end
    f = read_fundamentals(raw / files["fundamentals"], config.BBG_FUND_FIELDS)
    f = f.rename(columns=config.BBG_TO_COMPUSTAT)
    f["sec_id"] = f["ticker"].map(tick2id)
    f = f.dropna(subset=["sec_id"])
    f["dvc"] = f["dvc"].abs()
    f["period_end"] = month_end(f["period_end"])
    f["available_date"] = f["period_end"] + pd.offsets.MonthEnd(config.FUND_LAG_MONTHS)
    f = f.sort_values(["sec_id", "period_end"]).drop_duplicates(["sec_id", "period_end"], keep="last")
    write_table(f[["sec_id", "period_end", "available_date"] + config.ACCOUNTING_COLS], market,
                "fundamentals", extra_cols=config.ACCOUNTING_COLS)

    # market, risk-free, macro, factors
    ms = read_market_series(raw / files["market_series"])
    topix = ms[("TPX Index", "TOT_RETURN_INDEX_GROSS_DVDS")]
    topix_ret = topix.pct_change().dropna()
    # CHOICE: after the last membership month (Dec 2024) the weights use the last known members,
    # so the 2025 market return (needed for the last targets) uses the same index definition.
    last_me = uni["month_end"].max()
    tail = [uni[uni["month_end"] == last_me].assign(month_end=m)
            for m in pd.date_range(last_me + pd.offsets.MonthEnd(1), end, freq="ME")]
    uni_w = pd.concat([uni] + tail, ignore_index=True)
    vw = mk.value_weighted_market(daily, mon[["sec_id", "month_end", "mcap"]].dropna(), uni_w)
    # CHOICE: before the universe starts (1990-94) the market is the TOPIX total return.
    first_vw = vw.index.min()
    mkt = pd.concat([topix_ret[topix_ret.index < first_vw], vw]).sort_index()
    mkt = mkt[mkt.index.to_series().between(start, end)]
    rf = mk.rf_daily_from_yield(mkt.index, ms[(config.JP_RF_TICKER, "PX_LAST")], backfill=config.JP_RF_BACKFILL)
    md = pd.DataFrame({"date": mkt.index, "mkt": mkt.values, "rf": rf.values,
                       "mkt_topix": topix_ret.reindex(mkt.index).values})
    md = md.dropna(subset=["mkt"])
    both = md.dropna(subset=["mkt_topix"])
    both = both[both["date"] >= first_vw]
    log.info("JP market check: corr(own VW, TOPIX TR) = %.4f, mean daily diff = %.2e",
             both["mkt"].corr(both["mkt_topix"]), (both["mkt"] - both["mkt_topix"]).mean())
    write_table(md, market, "market_daily", extra_cols=["mkt_topix"])

    mm = pd.DataFrame({"mkt": mk.compound_monthly(md.set_index("date")["mkt"]),
                       "rf": mk.compound_monthly(md.set_index("date")["rf"].fillna(0.0))})
    mm["dfy"] = mk.dfy_monthly().reindex(mm.index)
    mm = mm.reset_index()
    write_table(mm[["month_end", "dfy", "rf", "mkt"]], market, "macro_monthly")

    _japan_factors(ms, md, mm, market)


def _japan_factors(ms, md, mm, market):
    """French Japan factors (USD) converted to yen; skipped with a warning if not downloaded."""
    fx = ms[("USDJPY Curncy", "PX_LAST")]
    for kind, rf_local in (("daily", md.set_index("date")["rf"]), ("monthly", mm.set_index("month_end")["rf"])):
        path = config.RAW_PUBLIC / f"french_japan_ff3_{kind}.parquet"
        ff5 = config.RAW_PUBLIC / "french_japan_ff5_monthly.parquet"
        if kind == "monthly" and ff5.exists():          # FF5 alphas need rmw and cma
            path = ff5
        if not path.exists():
            log.warning("Japan factors (%s) missing: run scripts/02_download_public.py", kind)
            continue
        f = pd.read_parquet(path).set_index("date")
        if kind == "monthly":
            f.index = (f.index + pd.offsets.MonthEnd(0))
            fx_k = fx.groupby(month_end(pd.Series(fx.index, index=fx.index))).last()
        else:
            fx_k = fx.reindex(f.index.union(fx.index)).ffill().reindex(f.index)
        loc = mk.factors_usd_to_local(f, fx_k.reindex(f.index), rf_local)
        key = "date" if kind == "daily" else "month_end"
        loc = loc.reset_index().rename(columns={"index": key, "date": key})
        write_table(loc, market, f"factors_{kind}")
