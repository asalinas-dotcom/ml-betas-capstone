"""Industry codes. Paper: Fama-French (1997) 48 industries from SIC codes (US).
Japan: GICS industry names from Bloomberg (D11). The model step turns codes into 0/1 dummies."""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)


def parse_siccodes(text: str) -> list[tuple[int, int, str]]:
    """Ken French's Siccodes48 file -> [(sic_from, sic_to, industry short name)]."""
    ranges, current = [], None
    for line in text.splitlines():
        head = re.match(r"^\s*(\d{1,2})\s+([A-Za-z]+)\s+\S", line)
        rng = re.match(r"^\s*(\d{4})-(\d{4})", line)
        if rng and current:
            ranges.append((int(rng.group(1)), int(rng.group(2)), current))
        elif head:
            current = head.group(2)
    return ranges


def sic_to_ff48(sic: pd.Series) -> pd.Series:
    """Map SIC codes (strings or numbers) to Fama-French 48 short names; unmatched -> 'Other'.
    If the Siccodes48 file was not downloaded: CHOICE fallback to the 2-digit SIC major group."""
    s = pd.to_numeric(sic, errors="coerce")
    path = config.RAW_PUBLIC / "ff48_siccodes.txt"
    if not path.exists():
        log.warning("ff48_siccodes.txt missing (run scripts/02_download_public.py): using 2-digit SIC groups")
        return ("SIC" + (s // 100).fillna(-1).astype(int).astype(str)).where(s.notna(), "Unknown")
    ranges = parse_siccodes(path.read_text(encoding="utf-8"))
    if len({r[2] for r in ranges}) < 40:      # an empty or broken file must not label every stock "Other"
        raise RuntimeError(f"{path} looks broken ({len(ranges)} SIC ranges): delete it and re-run 02_download_public.py")
    out = pd.Series("Other", index=sic.index, dtype=object)
    vals = s.to_numpy()
    for lo, hi, name in ranges:
        out[(vals >= lo) & (vals <= hi)] = name
    out[s.isna() | (s <= 0)] = "Unknown"
    return out
