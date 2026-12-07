"""Layer 1 -> 2, US: turn the WRDS extracts into the canonical tables.

Inputs (data/raw/wrds/, written by download_wrds.py): msenames, msf, dsf/dsf_YYYY, dsedelist,
msedelist, dsi, funda, ccmlink, ff3_daily, ff3_monthly, ff5_monthly (optional).

Run:  scripts/05_build_us.py
"""
from __future__ import annotations

import glob
import logging

import numpy as np
import pandas as pd

import config
from src.data import market as mk
from src.data.io import write_table
from src.data.schema import month_end

log = logging.getLogger(__name__)
_EXCH = {1: "NYSE", 2: "AMEX", 3: "NASDAQ"}
_FAR = pd.Timestamp("2099-12-31")


def _raw(name: str) -> pd.DataFrame:
    return pd.read_parquet(config.RAW_WRDS / f"{name}.parquet")


def _sid(permno: pd.Series) -> pd.Series:
    return "US_" + permno.astype("int64").astype(str)


def apply_delisting(ret: pd.DataFrame, delist: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Combine regular and delisting returns (Paper uses CRSP returns; delisting handling is a CHOICE).

    ret: permno, <date_col>, ret.  delist: permno, dlstdt, dlstcd, dlret.
    On the delisting date the return becomes (1 + ret)(1 + dlret) - 1, or dlret if ret is missing;
    a delisting date with no return row gets a new row. A missing dlret becomes
    config.DELIST_MISSING_PERF_RET for performance-related codes and 0 otherwise.
    For monthly data the delisting is matched to the calendar month.
    """
    dl = delist.dropna(subset=["dlstdt"]).copy()
    perf = dl["dlstcd"].isin(config.DELIST_PERF_CODES)
    dl["dlret"] = dl["dlret"].where(dl["dlret"].notna(), np.where(perf, config.DELIST_MISSING_PERF_RET, 0.0))
    out = ret.copy()
    if date_col == "month_end":
        dl[date_col] = month_end(dl["dlstdt"])
    else:
        dl[date_col] = pd.to_datetime(dl["dlstdt"])
    dl = dl[["permno", date_col, "dlret"]].drop_duplicates(["permno", date_col])
    out = out.merge(dl, on=["permno", date_col], how="outer")
    has_dl = out["dlret"].notna()
    out.loc[has_dl, "ret"] = np.where(out.loc[has_dl, "ret"].notna(),
                                      (1 + out.loc[has_dl, "ret"]) * (1 + out.loc[has_dl, "dlret"]) - 1,
                                      out.loc[has_dl, "dlret"])
    return out.drop(columns="dlret")


def _valid_names(rows: pd.DataFrame, names: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Attach the name record (share code, exchange, SIC) valid on each row's date."""
    m = rows.merge(names, on="permno", how="inner")
    m = m[(m[date_col] >= m["namedt"]) & (m[date_col] <= m["nameendt"].fillna(_FAR))]
    return m.drop_duplicates(["permno", date_col], keep="last")


def link_compustat(fa: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """Attach a CRSP permno to each Compustat firm-year. Adds columns permno and prim (1 = primary).

    CCM: the CRSP-Compustat Merged link valid on the fiscal period end (the standard).
    CUSIP (CHOICE, no CCM licence): Compustat's 8-digit CUSIP matched to CRSP's header CUSIP; firms
    still unmatched are tried against CRSP's historical CUSIPs (ncusip). A CUSIP that maps to more
    than one permno is dropped as ambiguous.
    """
    method = config.COMPUSTAT_LINK
    ccm_path = config.RAW_WRDS / "ccmlink.parquet"
    if method == "ccm" or (method == "auto" and ccm_path.exists()):
        link = pd.read_parquet(ccm_path)
        for c in ("linkdt", "linkenddt"):
            link[c] = pd.to_datetime(link[c])
        f = fa.merge(link, on="gvkey", how="inner")
        f = f[(f["datadate"] >= f["linkdt"]) & (f["datadate"] <= f["linkenddt"].fillna(_FAR))]
        f["prim"] = (f["linkprim"] == "P").astype(int)
        log.info("Compustat linked with CCM: %s firm-years", f"{len(f):,}")
        return f

    fa = fa.assign(cusip8=fa["cusip"].astype(str).str[:8])
    def unique_map(col):
        m = names[["permno", col]].dropna().drop_duplicates()
        m = m[m[col].astype(str).str.len() >= 8].assign(cusip8=lambda x: x[col].astype(str).str[:8])
        m = m.drop_duplicates(["cusip8", "permno"])
        ok = m.groupby("cusip8")["permno"].transform("nunique") == 1
        return m.loc[ok, ["cusip8", "permno"]].drop_duplicates()
    head = fa.merge(unique_map("cusip"), on="cusip8", how="inner")
    rest = fa[~fa["gvkey"].isin(head["gvkey"])]
    hist = rest.merge(unique_map("ncusip"), on="cusip8", how="inner")
    f = pd.concat([head, hist], ignore_index=True)
    f["prim"] = 1
    n_firms = fa["gvkey"].nunique()
    log.info("Compustat linked by CUSIP: %d of %d firms (%.1f%%; header %d, historical %d), %s firm-years",
             f["gvkey"].nunique(), n_firms, 100 * f["gvkey"].nunique() / max(n_firms, 1),
             head["gvkey"].nunique(), hist["gvkey"].nunique(), f"{len(f):,}")
    return f


def build(market: str = "us") -> None:
    s = config.SAMPLE[market]
    (config.CANON / market).mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp(s["data_start"]), pd.Timestamp(s["data_end"])
    names = _raw("msenames")
    for c in ("namedt", "nameendt"):
        names[c] = pd.to_datetime(names[c])

    # monthly file -> universe and monthly table
    msf = _raw("msf")
    msf["date"] = pd.to_datetime(msf["date"])
    msf = msf[msf["date"].between(start, end)]
    msf = _valid_names(msf, names, "date")
    msf["month_end"] = month_end(msf["date"])
    common = msf["shrcd"].isin(config.CRSP_SHRCD) & msf["exchcd"].isin(config.CRSP_EXCHCD)

    uni = msf.loc[common, ["permno", "month_end", "exchcd", "siccd"]].copy()
    uni["sec_id"] = _sid(uni["permno"])
    uni["exchange"] = uni["exchcd"].map(_EXCH).fillna("OTHER")
    uni["industry"] = uni["siccd"].fillna(0).astype(int).astype(str)   # SIC; mapped to FF48 in features
    write_table(uni[["sec_id", "month_end", "exchange", "industry"]], market, "universe")

    msf = msf[common].copy()
    msf["mcap"] = msf["prc"].abs() * msf["shrout"] / 1000.0           # shrout in thousands -> millions
    msf["prc_unadj"] = msf["prc"].abs()                                # for the $5 robustness sample
    keep = set(msf["permno"].unique())
    mdl = _raw("msedelist")
    mret = apply_delisting(msf[["permno", "month_end", "ret"]], mdl[mdl["permno"].isin(keep)], "month_end")
    mon = msf[["permno", "month_end", "mcap", "prc_unadj"]].merge(mret, on=["permno", "month_end"], how="outer")

    # daily file, year by year: returns with delisting, plus monthly price levels and traded value
    dl = _raw("dsedelist")
    dl = dl[dl["permno"].isin(keep)]
    daily_parts, agg_parts = [], []
    files = sorted(glob.glob(str(config.RAW_WRDS / "dsf" / "dsf_*.parquet")))
    if not files:
        raise FileNotFoundError("no daily CRSP files in data/raw/wrds/dsf; run download-wrds first")
    for path in files:
        d = pd.read_parquet(path)
        d["date"] = pd.to_datetime(d["date"])
        d = d[d["permno"].isin(keep) & d["date"].between(start, end)]
        if d.empty:
            continue
        r = apply_delisting(d[["permno", "date", "ret"]], dl[pd.to_datetime(dl["dlstdt"]).dt.year
                                                            == d["date"].dt.year.iloc[0]], "date")
        daily_parts.append(r.dropna(subset=["ret"]))
        d["month_end"] = month_end(d["date"])
        d["px"] = d["prc"].abs() / d["cfacpr"].where(d["cfacpr"] > 0)    # split-adjusted price
        d["dv"] = d["prc"].abs() * d["vol"]                               # dollars traded that day
        g = d.sort_values("date").groupby(["permno", "month_end"])
        agg_parts.append(pd.DataFrame({"px_close": g["px"].last(), "px_high": g["px"].max(),
                                       "dvol": g["dv"].sum(min_count=1) / 1e6}).reset_index())
        log.info("processed %s", path.rsplit("/", 1)[-1])

    daily = pd.concat(daily_parts, ignore_index=True)
    daily = daily[daily["date"].between(start, end)]
    daily = daily.sort_values(["permno", "date"]).reset_index(drop=True)
    perms = np.sort(daily["permno"].unique())
    daily["sec_id"] = pd.Categorical.from_codes(np.searchsorted(perms, daily["permno"]),
                                                categories=_sid(pd.Series(perms)).tolist())
    write_table(daily[["sec_id", "date", "ret"]], market, "daily_returns")

    mon = mon.merge(pd.concat(agg_parts, ignore_index=True), on=["permno", "month_end"], how="left")
    mon = mon[mon["month_end"].between(start, end + pd.offsets.MonthEnd(0))]
    mon["sec_id"] = _sid(mon["permno"])
    for c in ("ret", "px_close", "px_high", "mcap", "dvol", "prc_unadj"):
        mon[c] = mon[c].astype(float)
    write_table(mon[["sec_id", "month_end", "ret", "px_close", "px_high", "mcap", "dvol", "prc_unadj"]], market,
                "monthly", extra_cols=["prc_unadj"])

    # securities: latest name record; first listing date = first CRSP name date (Paper: AGE uses
    # the first CRSP appearance)
    nm = names[names["permno"].isin(keep)].sort_values(["permno", "namedt"])
    last = nm.groupby("permno").last()
    sec = pd.DataFrame({
        "sec_id": _sid(pd.Series(last.index)), "source_id": last.index.astype(str),
        "name": last["comnam"].astype(str).values, "status": np.where(last["nameendt"] >= end, "ACTV", "DLST"),
        "industry": last["siccd"].fillna(0).astype(int).astype(str).values,
        "sector": "Unknown", "ipo_date": nm.groupby("permno")["namedt"].min().values,
    })
    write_table(sec, market, "securities")

    # fundamentals: Compustat linked to CRSP (CCM link if available, else CUSIP; see config)
    fa = _raw("funda")
    fa["datadate"] = pd.to_datetime(fa["datadate"])
    f = link_compustat(fa, names)
    f = f[f["permno"].isin(keep)]
    f["period_end"] = month_end(f["datadate"])
    f = f.sort_values(["permno", "period_end", "prim", "datadate"]).drop_duplicates(["permno", "period_end"], keep="last")
    f["sec_id"] = _sid(f["permno"])
    f["available_date"] = f["period_end"] + pd.offsets.MonthEnd(config.FUND_LAG_MONTHS)
    items = config.COMPUSTAT_ITEMS
    for c in items:
        f[c] = f[c].astype(float)
    write_table(f[["sec_id", "period_end", "available_date"] + items], market, "fundamentals",
                extra_cols=config.ACCOUNTING_COLS)
    cov = uni[uni["month_end"] >= "1975-01-01"][["sec_id", "month_end"]].sort_values("month_end")
    av = f[["sec_id", "available_date"]].rename(columns={"available_date": "month_end"}).assign(has=1)
    av = av.astype({"month_end": "datetime64[ns]"}).sort_values("month_end")
    cov = pd.merge_asof(cov.astype({"month_end": "datetime64[ns]"}), av, on="month_end", by="sec_id")
    log.info("universe stock-months (1975+) with fundamentals available: %.1f%%", 100 * cov["has"].notna().mean())

    # market (CRSP VW incl. dividends), risk-free (FF daily rf), macro, factors
    dsi = _raw("dsi")
    dsi["date"] = pd.to_datetime(dsi["date"])
    ff_d = _raw("ff3_daily")
    ff_d["date"] = pd.to_datetime(ff_d["date"])
    md = dsi.rename(columns={"vwretd": "mkt"})[["date", "mkt"]]
    md = md[md["date"].between(start, end)].sort_values("date")
    dtb3 = config.RAW_PUBLIC / f"fred_{config.US_RF_FRED}.parquet"
    if dtb3.exists():      # Paper: 3-month T-bill
        y = pd.read_parquet(dtb3).dropna().set_index("date")["value"]
        md["rf"] = mk.rf_daily_from_yield(pd.DatetimeIndex(md["date"]), y).values
    else:
        log.warning("FRED DTB3 missing (run scripts/02_download_public.py); using the Fama-French 1-month rate")
        md = md.merge(ff_d[["date", "rf"]], on="date", how="left")
    md = md.astype({"mkt": float, "rf": float})
    write_table(md, market, "market_daily")

    ff_m = _raw("ff3_monthly")
    ff_m["month_end"] = month_end(ff_m["date"])
    mm = pd.DataFrame({"mkt": mk.compound_monthly(md.set_index("date")["mkt"]),
                       "rf": mk.compound_monthly(md.set_index("date")["rf"].fillna(0.0))})
    mm["dfy"] = mk.dfy_monthly().reindex(mm.index)
    write_table(mm.reset_index()[["month_end", "dfy", "rf", "mkt"]], market, "macro_monthly")

    fd = ff_d[ff_d["date"].between(start, end)][["date", "mktrf", "smb", "hml"]].astype(
        {"mktrf": float, "smb": float, "hml": float})
    write_table(fd, market, "factors_daily")
    fm = ff_m[["month_end", "mktrf", "smb", "hml"]].copy()
    try:
        f5 = _raw("ff5_monthly")
        f5["month_end"] = month_end(f5["date"])
        fm = fm.merge(f5[["month_end", "rmw", "cma"]], on="month_end", how="left")
    except FileNotFoundError:
        log.warning("ff5_monthly missing; monthly factors are FF3 only")
    fm = fm[fm["month_end"].between(start, end + pd.offsets.MonthEnd(0))]
    write_table(fm.astype({c: float for c in fm.columns if c != "month_end"}), market, "factors_monthly")
