"""Read and write canonical tables, with a manifest of row counts and date ranges."""
from __future__ import annotations

import json
import logging
from datetime import datetime

import pandas as pd

import config
from src.data.schema import validate

log = logging.getLogger(__name__)


def table_path(market: str, table: str):
    return config.CANON / market / f"{table}.parquet"


def write_table(df: pd.DataFrame, market: str, table: str, extra_cols: list[str] | None = None) -> None:
    validate(df, table, extra_cols)
    path = table_path(market, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if "sec_id" in out.columns and not isinstance(out["sec_id"].dtype, pd.CategoricalDtype):
        out["sec_id"] = out["sec_id"].astype("category")     # compact in memory and on disk
    out.to_parquet(path, index=False)
    _update_manifest(market, table, out)
    log.info("wrote %s/%s: %s rows", market, table, f"{len(out):,}")


def read_table(market: str, table: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(table_path(market, table), columns=columns)


def _update_manifest(market: str, table: str, df: pd.DataFrame) -> None:
    path = config.CANON / market / "_manifest.json"
    man = json.loads(path.read_text()) if path.exists() else {}
    entry = {"rows": int(len(df)), "written": datetime.now().isoformat(timespec="seconds")}
    for c in ("date", "month_end", "period_end"):
        if c in df.columns:
            entry["first"] = str(df[c].min().date())
            entry["last"] = str(df[c].max().date())
            break
    if "sec_id" in df.columns:
        entry["securities"] = int(df["sec_id"].nunique())
    man[table] = entry
    path.write_text(json.dumps(man, indent=2))
