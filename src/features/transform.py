"""Cross-sectional winsorizing, ranking to (-1, 1), and missing-value imputation."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)


def winsorize_rank(df: pd.DataFrame, cols: list[str], by: str = "month_end") -> pd.DataFrame:
    """Paper: winsorize each characteristic at the 0.5% / 99.5% cross-sectional percentiles, then
    rank within the month and map to (-1, 1): (rank - 0.5) / n * 2 - 1, ties averaged.
    Missing values stay missing. Winsorizing only changes ranks by tying the extreme values."""
    out = df.copy()
    lo, hi = config.WINSOR
    g = out.groupby(by, observed=True)
    for c in cols:
        ql = out[by].map(g[c].quantile(lo))
        qh = out[by].map(g[c].quantile(hi))
        w = out[c].clip(lower=ql.astype(float), upper=qh.astype(float))
        r = w.groupby(out[by]).rank(method="average")
        n = w.notna().groupby(out[by]).transform("sum")
        out[c] = (r - 0.5) / n * 2.0 - 1.0
    return out


def impute(df: pd.DataFrame, cols: list[str], by: str = "month_end") -> tuple[pd.DataFrame, pd.Series]:
    """Freyberger, Hoeppner, Neuhierl and Weber (2024), in rank space (agreed).

    For month t: take the complete cases (no missing among cols) in months t-59..t (an expanding
    window before 60 months exist, so no future data is used). For each pattern of missing columns
    among month-t rows, regress the missing columns on a constant and the observed ones over those
    complete cases, and fill the gaps with the fitted values (clipped to [-1, 1]).
    The regressions use normal equations built from per-month Gram matrices, so each pattern costs
    one small linear solve. Returns the filled frame and the number of imputed cells per row.
    """
    order = np.argsort(df[by].to_numpy(), kind="stable")      # rows grouped by month, order kept
    X = df[cols].to_numpy(dtype=float)[order]
    miss = np.isnan(X)
    months = df[by].to_numpy()[order]
    uniq, start = np.unique(months, return_index=True)
    stop = np.append(start[1:], len(df))
    k = len(cols)

    # per-month Gram matrices of [1, X] over complete rows
    grams = np.zeros((len(uniq), k + 1, k + 1))
    ncomp = np.zeros(len(uniq))
    for m, (a, b) in enumerate(zip(start, stop)):
        rows = ~miss[a:b].any(axis=1)
        Z = np.column_stack([np.ones(rows.sum()), X[a:b][rows]])
        grams[m] = Z.T @ Z
        ncomp[m] = rows.sum()
    cg, cn = np.cumsum(grams, axis=0), np.cumsum(ncomp)

    filled = X.copy()
    n_imp = miss.sum(axis=1)
    W = config.IMPUTE_WINDOW
    for m, (a, b) in enumerate(zip(start, stop)):
        if not miss[a:b].any():
            continue
        lo = m - W
        G = cg[m] - (cg[lo] if lo >= 0 else 0)
        nc = cn[m] - (cn[lo] if lo >= 0 else 0)
        block, mb = filled[a:b], miss[a:b]
        if nc < config.IMPUTE_MIN_COMPLETE:
            block[mb] = 0.0
            continue
        pats, inv = np.unique(mb, axis=0, return_inverse=True)
        for p_i, pat in enumerate(pats):
            if not pat.any():
                continue
            rows = np.where(inv.ravel() == p_i)[0]
            obs = np.concatenate([[0], np.where(~pat)[0] + 1])
            mis = np.where(pat)[0] + 1
            beta = np.linalg.lstsq(G[np.ix_(obs, obs)], G[np.ix_(obs, mis)], rcond=None)[0]
            Zo = np.column_stack([np.ones(len(rows)), block[np.ix_(rows, obs[1:] - 1)]])
            block[np.ix_(rows, mis - 1)] = np.clip(Zo @ beta, -1.0, 1.0)
        filled[a:b] = block
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    out = df.copy()
    out[cols] = filled[back]                                   # original row order and index
    n_imp = n_imp[back]
    log.info("imputation: %.1f%% of characteristic cells filled; %.1f%% of rows had at least one gap",
             100 * miss.mean(), 100 * (n_imp > 0).mean())
    return out, pd.Series(n_imp, index=df.index, name="n_imputed")
