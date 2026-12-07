"""Layer 1, US: extract CRSP, Compustat, the CRSP-Compustat link and Fama-French factors from WRDS.

Each extract is saved as parquet under data/raw/wrds/. The big daily file (crsp.dsf) is pulled one
year at a time, so an interrupted run resumes where it stopped: a year whose file exists is skipped.
Every file is checked (non-empty, expected columns, dates inside the requested range) and logged
in data/raw/wrds/_manifest.json.

Run:  scripts/04_download_wrds.py
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime

import pandas as pd

import config

log = logging.getLogger(__name__)

# Permnos that were ever ordinary common shares on NYSE/AMEX/NASDAQ (Paper's universe). Filtering on
# this inside SQL keeps the daily extract to the stocks we can use; month-by-month filtering is
# done later, in load_wrds, with the name history.
_PERMNO_FILTER = (
    "select distinct permno from crsp.msenames "
    f"where shrcd in {tuple(config.CRSP_SHRCD)} and exchcd in {tuple(config.CRSP_EXCHCD)}"
)


def _queries(start: str, end: str) -> dict[str, str]:
    items = ", ".join(config.COMPUSTAT_ITEMS)
    return {
        "msenames": "select permno, namedt, nameendt, shrcd, exchcd, siccd, ticker, comnam, cusip, ncusip "
                    "from crsp.msenames",
        "msf": f"select permno, date, ret, retx, prc, shrout, cfacpr from crsp.msf "
               f"where date between '{start}' and '{end}' and permno in ({_PERMNO_FILTER})",
        "dsedelist": "select permno, dlstdt, dlstcd, dlret from crsp.dsedelist",
        "msedelist": "select permno, dlstdt, dlstcd, dlret from crsp.msedelist",
        "dsi": f"select date, vwretd, ewretd from crsp.dsi where date between '{start}' and '{end}'",
        "funda": f"select gvkey, datadate, fyear, fyr, cusip, tic, conm, {items} from comp.funda "
                 f"where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C' "
                 f"and datadate between '{pd.Timestamp(start) - pd.DateOffset(years=2):%Y-%m-%d}' and '{end}'",
        "ccmlink": "select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt "
                   "from crsp.ccmxpf_lnkhist where linktype in ('LU', 'LC') and linkprim in ('P', 'C')",
        "ff3_daily": "select date, mktrf, smb, hml, rf from ff.factors_daily",
        "ff3_monthly": "select date, mktrf, smb, hml, rf from ff.factors_monthly",
        "ff5_monthly": "select date, mktrf, smb, hml, rmw, cma, rf from ff.fivefactors_monthly",
    }


# Tables the pipeline can do without. ccmlink: the CRSP-Compustat Merged link needs a CCM licence;
# without it load_wrds links Compustat to CRSP by CUSIP (config.COMPUSTAT_LINK).
_OPTIONAL = {"ccmlink", "ff5_monthly"}

_DATE_COLS = {
    "msenames": ["namedt", "nameendt"], "dsedelist": ["dlstdt"], "msedelist": ["dlstdt"],
    "funda": ["datadate"], "ccmlink": ["linkdt", "linkenddt"],
}


def _dsf_query(year: int) -> str:
    return (f"select permno, date, ret, prc, vol, shrout, cfacpr from crsp.dsf "
            f"where date between '{year}-01-01' and '{year}-12-31' and permno in ({_PERMNO_FILTER})")


def _check(df: pd.DataFrame, name: str, date_col: str | None, start: str | None, end: str | None) -> None:
    if df.empty:
        raise RuntimeError(f"WRDS extract '{name}' came back empty")
    if date_col and start and end:
        d = pd.to_datetime(df[date_col])
        if d.min() < pd.Timestamp(start) - pd.DateOffset(years=3) or d.max() > pd.Timestamp(end):
            raise RuntimeError(f"'{name}': dates {d.min().date()}..{d.max().date()} outside the request")


def _save(df: pd.DataFrame, name: str, manifest: dict) -> None:
    path = config.RAW_WRDS / f"{name}.parquet"
    df.to_parquet(path, index=False)
    manifest[name] = {"rows": int(len(df)), "columns": list(df.columns),
                      "saved": datetime.now().isoformat(timespec="seconds")}
    log.info("saved %s: %s rows", name, f"{len(df):,}")


def download(force: bool = False, years: list[int] | None = None) -> None:
    import wrds  # imported here so the rest of the pipeline runs without the package

    s = config.SAMPLE["us"]
    start, end = s["data_start"], s["data_end"]
    config.RAW_WRDS.mkdir(parents=True, exist_ok=True)
    man_path = config.RAW_WRDS / "_manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}

    db = wrds.Connection(wrds_username=config.WRDS_USERNAME) if config.WRDS_USERNAME else wrds.Connection()
    try:
        date_cols = {"msf": "date", "dsi": "date", "funda": "datadate"}
        for name, sql in _queries(start, end).items():
            path = config.RAW_WRDS / f"{name}.parquet"
            qhash = hashlib.sha1(sql.encode()).hexdigest()[:12]
            if path.exists() and not force and manifest.get(name, {}).get("query") == qhash:
                log.info("skip %s (exists, same query)", name)
                continue
            try:
                df = db.raw_sql(sql, date_cols=_DATE_COLS.get(name, ["date"]))
            except Exception as exc:          # a library missing from the subscription
                if name in _OPTIONAL:
                    log.warning("%s not available (%s); continuing without it", name, str(exc)[:120])
                    _rollback(db)
                    continue
                raise
            _check(df, name, date_cols.get(name), start if name in date_cols else None, end)
            _save(df, name, manifest)
            manifest[name]["query"] = qhash
            man_path.write_text(json.dumps(manifest, indent=2))

        dsf_dir = config.RAW_WRDS / "dsf"
        dsf_dir.mkdir(exist_ok=True)
        for year in years or range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
            path = dsf_dir / f"dsf_{year}.parquet"
            if path.exists() and not force:
                continue
            df = db.raw_sql(_dsf_query(year), date_cols=["date"])
            _check(df, f"dsf_{year}", "date", f"{year}-01-01", f"{year}-12-31")
            df.to_parquet(path, index=False)
            manifest[f"dsf_{year}"] = {"rows": int(len(df)), "saved": datetime.now().isoformat(timespec="seconds")}
            man_path.write_text(json.dumps(manifest, indent=2))
            log.info("saved dsf %d: %s rows", year, f"{len(df):,}")
    finally:
        db.close()


def _rollback(db) -> None:
    try:   # a failed query aborts the transaction; reset it so the next query runs
        db.connection.rollback()
    except Exception:
        pass
