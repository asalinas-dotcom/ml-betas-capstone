"""Month x stock grids and the monthly 'sufficient statistics' behind every beta.

Why: a rolling OLS beta over any whole number of months only needs, per stock and month, the sums
n, sum x, sum y, sum x^2, sum xy (x = market, y = stock). Summing those over a window gives the
exact regression, so the 3-month, 1-year and forward 12-month betas all come from one pass over
the daily data, then cheap cumulative sums over months.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import month_end


class Grid:
    """Maps (sec_id, month_end) pairs to positions in dense [month, stock] arrays."""

    def __init__(self, months: pd.DatetimeIndex, secs):
        self.months = pd.DatetimeIndex(months)
        self.secs = pd.Index(sorted(set(secs)))
        self.T, self.N = len(self.months), len(self.secs)

    def pos(self, sec_id, me):
        i = self.months.get_indexer(pd.DatetimeIndex(me))
        j = self.secs.get_indexer(pd.Index(sec_id))
        return i, j

    def to_grid(self, df: pd.DataFrame, col: str, fill=np.nan) -> np.ndarray:
        a = np.full((self.T, self.N), fill, dtype=float)
        i, j = self.pos(df["sec_id"], df["month_end"])
        ok = (i >= 0) & (j >= 0)
        a[i[ok], j[ok]] = df[col].to_numpy(dtype=float)[ok]
        return a

    def to_long(self, arrays: dict[str, np.ndarray]) -> pd.DataFrame:
        out = pd.DataFrame({"month_end": np.repeat(self.months, self.N),
                            "sec_id": np.tile(self.secs, self.T)})
        for k, a in arrays.items():
            out[k] = a.ravel()
        return out


def window_sum(a: np.ndarray, k: int) -> np.ndarray:
    """Sum over the k months ending at each month (months t-k+1..t); NaN treated as 0."""
    c = np.cumsum(np.nan_to_num(a), axis=0)
    out = c.copy()
    out[k:] = c[k:] - c[:-k]
    return out


def forward_sum(a: np.ndarray, k: int) -> np.ndarray:
    """Sum over the k months after each month (months t+1..t+k); NaN where the window runs past the data."""
    c = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(np.nan_to_num(a), axis=0)])
    out = np.full(a.shape, np.nan)
    T = a.shape[0]
    out[: T - k] = c[k + 1:] - c[1: T - k + 1]
    return out


def ols_slope(n, sx, sy, sxx, sxy):
    """Slope of y on x with intercept, from sums."""
    den = n * sxx - sx * sx
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (n * sxy - sx * sy) / den, np.nan)


def daily_month_stats(daily: pd.DataFrame, market: pd.DataFrame, factors: pd.DataFrame | None,
                      log_floor: float) -> pd.DataFrame:
    """Per stock-month sums from daily data (one year at a time to save memory).

    Simple excess returns (historical betas): n, sx, sy, sxx, sxy.
    Log excess returns (target, no intercept): ln, lxx, lxy.
    FF3 regression of the stock's excess return on mktrf, smb, hml (IVOL): residual variance.
    """
    m = market.set_index("date")
    x_s = (m["mkt"] - m["rf"]).rename("x")
    x_l = (np.log1p(m["mkt"].clip(lower=log_floor)) - np.log1p(m["rf"].fillna(0))).rename("xl")
    rf = m["rf"].fillna(0).rename("rf")
    f = factors.set_index("date")[["mktrf", "smb", "hml"]] if factors is not None else None
    parts = []
    years = daily["date"].dt.year
    for yr in np.unique(years):
        d = daily.loc[years == yr, ["sec_id", "date", "ret"]]
        d = d.join(x_s, on="date").join(x_l, on="date").join(rf, on="date")
        d = d.dropna(subset=["ret", "x"])
        d["y"] = d["ret"] - d["rf"]
        d["yl"] = np.log1p(d["ret"].clip(lower=log_floor)) - np.log1p(d["rf"])
        d["month_end"] = month_end(d["date"])
        d["xx"], d["xy"] = d["x"] ** 2, d["x"] * d["y"]
        d["lxx"], d["lxy"] = d["xl"] ** 2, d["xl"] * d["yl"]
        g = d.groupby(["sec_id", "month_end"], observed=True)
        s = pd.DataFrame({"n": g.size(), "sx": g["x"].sum(), "sy": g["y"].sum(), "sxx": g["xx"].sum(),
                          "sxy": g["xy"].sum(), "lxx": g["lxx"].sum(), "lxy": g["lxy"].sum()})
        s["ln"] = s["n"]
        if f is not None:
            s = s.join(_ff3_resid_var(d.join(f, on="date")))
        parts.append(s.reset_index())
    return pd.concat(parts, ignore_index=True)


def _ff3_resid_var(d: pd.DataFrame) -> pd.DataFrame:
    """Residual variance of the daily FF3 regression within each stock-month (normal equations)."""
    d = d.dropna(subset=["mktrf", "smb", "hml"])
    X = np.column_stack([np.ones(len(d)), d["mktrf"], d["smb"], d["hml"]])
    y = d["y"].to_numpy()
    k = X.shape[1]
    cols = {}
    for a in range(k):
        for b in range(a, k):
            cols[f"x{a}{b}"] = X[:, a] * X[:, b]
        cols[f"xy{a}"] = X[:, a] * y
    cols["yy"] = y * y
    t = pd.DataFrame(cols, index=d.index)
    t["sec_id"], t["month_end"] = d["sec_id"].values, d["month_end"].values
    g = t.groupby(["sec_id", "month_end"], observed=True).sum()
    XtX = np.zeros((len(g), k, k))
    for a in range(k):
        for b in range(a, k):
            XtX[:, a, b] = XtX[:, b, a] = g[f"x{a}{b}"].to_numpy()
    Xty = np.column_stack([g[f"xy{a}"] for a in range(k)])
    n = g["x00"].to_numpy()
    ok = n > k + 1
    beta = np.full((len(g), k), np.nan)
    try:
        beta[ok] = np.linalg.solve(XtX[ok], Xty[ok][..., None])[..., 0]
    except np.linalg.LinAlgError:      # singular month for some stock: solve one by one
        for r in np.where(ok)[0]:
            try:
                beta[r] = np.linalg.solve(XtX[r], Xty[r])
            except np.linalg.LinAlgError:
                pass
    rss = g["yy"].to_numpy() - np.einsum("ij,ij->i", beta, Xty)
    with np.errstate(invalid="ignore", divide="ignore"):
        ivar = np.where(ok, np.maximum(rss, 0) / (n - k), np.nan)
    return pd.DataFrame({"ivar": ivar, "ivn": n}, index=g.index)
