"""Layer 1, public sources: FRED (default spread) and Ken French's Japan factors.

Each download is checked before it is saved: the project's earlier run saved an HTML error page
that came back with status 200, so a file is kept only if it parses into the expected table.

Run:  scripts/02_download_public.py
"""
from __future__ import annotations

import io
import logging
import urllib.request
import zipfile

import pandas as pd

import config

log = logging.getLogger(__name__)
_UA = {"User-Agent": "Mozilla/5.0 (academic research; ML betas capstone)"}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fred(series: str) -> pd.DataFrame:
    raw = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}")
    if raw.lstrip()[:1] == b"<":
        raise RuntimeError(f"FRED {series}: got HTML, not CSV")
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if df["value"].notna().sum() < 100:
        raise RuntimeError(f"FRED {series}: too few observations")
    return df


def parse_french_csv(text: str) -> pd.DataFrame:
    """First table of a Ken French CSV: rows start with YYYYMM or YYYYMMDD; values in percent."""
    rows, header = [], None
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if header is None and len(parts) > 2 and parts[0] == "" and "Mkt-RF" in parts:
            header = ["date"] + parts[1:]
            continue
        if header is not None:
            if parts[0].isdigit() and len(parts[0]) in (6, 8):
                rows.append(parts[:len(header)])
            elif rows:          # the first table has ended (annual block follows)
                break
    if not rows:
        raise RuntimeError("French file: no data rows found")
    df = pd.DataFrame(rows, columns=header)
    fmt = "%Y%m%d" if len(df.iloc[0, 0]) == 8 else "%Y%m"
    df["date"] = pd.to_datetime(df["date"], format=fmt)
    for c in header[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0     # percent -> decimal
    df.columns = [c.lower().replace("-", "") for c in df.columns]   # mktrf, smb, hml, rmw, cma, rf
    return df


def download(force: bool = False) -> None:
    config.RAW_PUBLIC.mkdir(parents=True, exist_ok=True)
    for s in config.FRED_SERIES:
        path = config.RAW_PUBLIC / f"fred_{s}.parquet"
        if path.exists() and not force:
            continue
        fred(s).to_parquet(path, index=False)
        log.info("saved FRED %s", s)
    path = config.RAW_PUBLIC / "ff48_siccodes.txt"
    if force or not path.exists():
        try:
            raw = _get(config.FRENCH_URL + config.FRENCH_SIC48)
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                text = z.read(z.namelist()[0]).decode("latin-1")
            if "Agric" not in text:
                raise RuntimeError("unexpected content")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")       # write fully, then rename: no half-written file
            tmp.replace(path)
            log.info("saved Fama-French 48 industry SIC codes")
        except Exception as exc:
            log.warning("Siccodes48 failed: %s (industries fall back to 2-digit SIC)", str(exc)[:150])
    for name, fname in config.FRENCH_JAPAN_FILES.items():
        path = config.RAW_PUBLIC / f"french_japan_{name}.parquet"
        if path.exists() and not force:
            continue
        try:
            raw = _get(config.FRENCH_URL + fname)
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                text = z.read(z.namelist()[0]).decode("latin-1")
            parse_french_csv(text).to_parquet(path, index=False)
            log.info("saved French Japan %s", name)
        except Exception as exc:
            # TO VERIFY: file names on the French site; if one fails, factors for Japan are built
            # from our own universe instead (see methods log).
            log.warning("French Japan %s failed: %s", name, str(exc)[:150])
