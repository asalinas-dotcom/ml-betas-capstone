"""Cleaning of Bloomberg daily returns (Japan). CRSP returns are used as they are (Paper).

CHOICE, two rules, applied in this order; every change is written to a corrections report:
1. Spike and reversal: a move above SPIKE_MOVE in one day that the next day undoes (the two-day
   return within +/-SPIKE_TWO_DAY) is a bad print. The bad day is dropped and the next day gets
   the combined two-day return, so the price path skips the bad level.
2. Implausible jump: a single-day return above MAX_UP (a tripling) that is not reversed is set to
   missing. Japanese daily price limits make such moves impossible in one session; they come from
   unadjusted corporate actions or index rebasing in the source.
Large falls are kept: bankruptcies are real and a -90% day is possible for low-priced stocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPIKE_MOVE = 0.5
SPIKE_TWO_DAY = 0.25
MAX_UP = 2.0


def clean_daily_returns(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """d: sec_id, date, ret (sorted or not). Returns (cleaned d, corrections report)."""
    d = d.sort_values(["sec_id", "date"]).reset_index(drop=True)
    same_next = d["sec_id"].eq(d["sec_id"].shift(-1))
    nxt = d["ret"].shift(-1).where(same_next)
    two = (1 + d["ret"]) * (1 + nxt) - 1
    spike = (d["ret"].abs() > SPIKE_MOVE) & nxt.notna() & (two.abs() < SPIKE_TWO_DAY) \
        & (np.sign(d["ret"]) != np.sign(nxt))
    # do not let one reversal day serve two spikes
    spike &= ~spike.shift(1, fill_value=False)
    after = spike.shift(1, fill_value=False)

    report = []
    report.append(d.loc[spike, ["sec_id", "date", "ret"]].assign(rule="spike_dropped"))
    new_after = two.shift(1)[after]
    report.append(d.loc[after, ["sec_id", "date", "ret"]].assign(rule="reversal_combined", new_ret=new_after))
    d.loc[after, "ret"] = new_after
    d = d.loc[~spike].reset_index(drop=True)

    jump = d["ret"] > MAX_UP
    report.append(d.loc[jump, ["sec_id", "date", "ret"]].assign(rule="jump_set_missing"))
    d.loc[jump, "ret"] = np.nan
    rep = pd.concat(report, ignore_index=True).rename(columns={"ret": "old_ret"})
    return d.dropna(subset=["ret"]).reset_index(drop=True), rep
