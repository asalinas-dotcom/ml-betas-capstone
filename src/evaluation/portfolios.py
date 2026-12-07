"""Economic value of the beta forecasts (Paper, Section VI, Tables 4-6), plus the course's
implementation metrics: Sharpe ratio, drawdown, turnover and transaction costs.

Every portfolio is formed at the end of month t from information up to t (forecast beta_hat for
month t, characteristics at t) and earns the return of month t+1 (ret_next). Ex post betas are the
weighted realized betas over t+1..t+12 (the target y), as in the paper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import logging

from scipy.optimize import brentq

from src.evaluation.stats import newey_west_se, nw_regression

log = logging.getLogger(__name__)
MVP_CAP = 0.05          # Paper: 0 <= w <= 5%
COST_BPS = 10           # CHOICE: one-way transaction cost, in basis points, for net-of-cost results
DECILES = 10


# ----------------------------------------------------------------------------- helpers
def deciles(x: pd.Series, month: pd.Series) -> pd.Series:
    """Decile 1..10 within each month (ties broken by order)."""
    r = x.groupby(month.to_numpy()).rank(method="first", pct=True)
    return np.ceil(r * DECILES).clip(1, DECILES)


def realized_beta(w: np.ndarray, y: np.ndarray) -> float:
    """Weighted realized beta; stocks without a 12-month target are left out and the weights rescaled."""
    ok = np.isfinite(y)
    return float(w[ok] @ y[ok] / w[ok].sum()) * w.sum() if ok.any() else np.nan


def beta_one_weights(w0: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Paper eq. (5): min sum (w - w0)^2 s.t. w >= 0, sum w b = 1.  Solution w = max(w0 + lam b, 0)."""
    pos = b > 0
    if not pos.any():
        return np.full_like(w0, np.nan)
    g = lambda lam: b @ np.maximum(w0 + lam * b, 0) - 1
    lo = -np.max(w0[pos] / b[pos]) - 1e-12
    hi = 1.0
    while g(hi) < 0:
        hi *= 2
    return np.maximum(w0 + brentq(g, lo, hi, xtol=1e-14) * b, 0)


def mvp_weights(b: np.ndarray, s2m: float, d2: np.ndarray, cap: float = MVP_CAP) -> np.ndarray:
    """Paper eq. (6) with the single-factor covariance s2m b b' + diag(d2):
    min w' Omega w  s.t. 0 <= w <= cap, sum w = 1.
    KKT: w_i = clip((lam - s2m b_i beta_p) / d2_i, 0, cap), with beta_p = b'w and sum w = 1."""
    def w_given(beta_p):
        c = s2m * b * beta_p
        f = lambda lam: np.clip((lam - c) / d2, 0, cap).sum() - 1
        lam = brentq(f, c.min(), (cap * d2 + c).max(), xtol=1e-14)
        return np.clip((lam - c) / d2, 0, cap)
    h = lambda bp: b @ w_given(bp) - bp
    lo, hi = b.min(), b.max()
    bp = lo if h(lo) <= 0 else (hi if h(hi) >= 0 else brentq(h, lo, hi, xtol=1e-12))
    return w_given(bp)


def turnover(prev: pd.Series | None, prev_ret: pd.Series | None, cur: pd.Series) -> float:
    """One-way turnover: sum |w_t - w_{t-1} drifted by month-t returns| / 2 (signed weights, positions
    that leave the portfolio count as sold)."""
    if prev is None:
        return np.nan
    r = prev_ret.reindex(prev.index).fillna(0.0)
    gross = prev.abs().sum()
    drift = prev * (1 + r)
    drift = drift / drift.abs().sum() * gross if drift.abs().sum() > 0 else drift
    a = drift.reindex(drift.index.union(cur.index), fill_value=0.0)
    c = cur.reindex(a.index, fill_value=0.0)
    return float((c - a).abs().sum() / 2)


def performance(r: pd.Series, to: pd.Series | None = None, cost_bps: float = COST_BPS) -> dict:
    """Annualized risk and return measures of monthly (excess) returns."""
    r = r.dropna()
    wealth = (1 + r).cumprod()
    dd = 1 - wealth / wealth.cummax()
    out = {"mean_%": 1200 * r.mean(), "std_%": 100 * np.sqrt(12) * r.std(),
           "downside_%": 100 * np.sqrt(12 * (np.minimum(r, 0) ** 2).mean()),
           "sharpe": np.sqrt(12) * r.mean() / r.std(), "min_%": 100 * r.min(),
           "maxdd_%": 100 * dd.max(), "terminal_value": wealth.iloc[-1], "months": len(r)}
    if to is not None:
        to = to.reindex(r.index)
        net = r - 2 * cost_bps / 1e4 * to.fillna(0)          # buy and sell legs: cost on both sides
        out.update({"turnover_%": 100 * to.mean(), "net_mean_%": 1200 * net.mean(),
                    "net_sharpe": np.sqrt(12) * net.mean() / net.std(),
                    "breakeven_bps": 1e4 * r.mean() / (2 * to.mean()) if to.mean() > 0 else np.nan})
    return out


def alphas(r: pd.Series, factors: pd.DataFrame | None) -> dict:
    """Annualized CAPM and FF5 alphas with Newey-West t-statistics (4 lags, Paper)."""
    out = {}
    if factors is None:
        return out
    f = factors.reindex(r.index)
    for name, cols in (("capm", ["mktrf"]), ("ff5", ["mktrf", "smb", "hml", "rmw", "cma"])):
        if not set(cols) <= set(f.columns) or f[cols].isna().all().any():
            log.warning("%s alpha skipped: factor columns %s missing", name.upper(), cols)
            continue
        X = np.column_stack([np.ones(len(r)), f[cols].to_numpy()])
        b, t = nw_regression(r.to_numpy(), X, 4)
        out[f"alpha_{name}_%"], out[f"t_alpha_{name}"] = 1200 * b[0], t[0]
    return out


# ----------------------------------------------------------------------------- Table 4
def anomaly_hedging(df: pd.DataFrame, model: str, signals: dict[str, str]) -> pd.DataFrame:
    """Ex post betas of the beta-one long (top decile) and short (bottom decile) portfolios and of the
    ex ante market-neutral long-short portfolio. Weights: market caps adjusted by eq. (5)."""
    rows = []
    for name, col in signals.items():
        dec = deciles(df[col], df["month_end"])
        res = []
        for me, g in df.assign(dec=dec).groupby("month_end"):
            r = {"month_end": me}
            for leg, d in (("H", DECILES), ("L", 1)):
                s = g[(g["dec"] == d) & g[model].notna()]
                w = beta_one_weights((s["w"] / s["w"].sum()).to_numpy(), s[model].to_numpy())
                r[leg] = realized_beta(w, s["y"].to_numpy())
            res.append(r)
        res = pd.DataFrame(res).set_index("month_end")
        res["HML"] = res["H"] - res["L"]
        out = {"signal": name}
        for leg, null in (("HML", 0.0), ("H", 1.0), ("L", 1.0)):
            x = res[leg].dropna()
            out[f"beta_{leg}"] = x.mean()
            out[f"t_{leg}"] = (x.mean() - null) / newey_west_se(x.to_numpy(), 11)
        rows.append(out)
    return pd.DataFrame(rows).set_index("signal")


# ----------------------------------------------------------------------------- Table 5
def anomaly_performance(df: pd.DataFrame, model: str, mkt_next: pd.Series,
                        factors: pd.DataFrame | None) -> pd.DataFrame:
    """Market-neutral MOM (long D10, short D1), IVOL and BAB (long D1, short D10) decile strategies,
    value-weighted legs (CHOICE: the paper does not state the leg weighting), hedged with a market
    position equal to minus the predicted long-short beta. Investable stocks only."""
    specs = {"MOM": ("raw_mom", DECILES, 1), "IVOL": ("raw_ivol", 1, DECILES), "BAB": (model, 1, DECILES)}
    rows = []
    for name, (col, long_d, short_d) in specs.items():
        d = df[df[col].notna() & df[model].notna()]
        if d.empty:
            log.warning("%s: no data for the %s signal (%s); strategy skipped", model, name, col)
            continue
        dec = deciles(d[col], d["month_end"])
        rets, betas, tos = {}, {}, {}
        prev = prev_ret = None
        for me, g in d.assign(dec=dec).groupby("month_end"):
            L, S = g[g["dec"] == long_d], g[g["dec"] == short_d]
            wl, ws = (L["w"] / L["w"].sum()).to_numpy(), (S["w"] / S["w"].sum()).to_numpy()
            bhat = wl @ L[model].to_numpy() - ws @ S[model].to_numpy()          # predicted long-short beta
            raw = np.nansum(wl * L["ret_next"].to_numpy()) - np.nansum(ws * S["ret_next"].to_numpy())
            rets[me] = raw - bhat * mkt_next.get(me, np.nan)
            betas[me] = realized_beta(wl, L["y"].to_numpy()) - realized_beta(ws, S["y"].to_numpy()) - bhat
            wpos = pd.Series(np.r_[wl, -ws], index=np.r_[L["sec_id"].to_numpy(), S["sec_id"].to_numpy()])
            tos[me] = turnover(prev, prev_ret, wpos)
            prev = wpos
            prev_ret = pd.Series(np.r_[L["ret_next"].to_numpy(), S["ret_next"].to_numpy()], index=wpos.index)
        hold = pd.Series(rets, dtype=float).sort_index()
        hold.index = pd.DatetimeIndex(hold.index) + pd.offsets.MonthEnd(1)      # returns are earned in month t+1
        b = pd.Series(betas).sort_index().dropna()
        out = {"strategy": name, **alphas(hold, factors),
               "beta_ex_post": b.mean(), "t_beta": b.mean() / newey_west_se(b.to_numpy(), 11)}
        to = pd.Series(tos).sort_index()
        to.index = hold.index
        out.update(performance(hold, to))
        rows.append(out)
    return pd.DataFrame(rows).set_index("strategy")


# ----------------------------------------------------------------------------- Table 6
def min_variance(df: pd.DataFrame, model: str, s2m: pd.Series, rf_next: pd.Series,
                 mkt_next: pd.Series) -> tuple[dict, pd.Series]:
    """Long-only MVP with the single-factor covariance built from the model's betas; market and
    idiosyncratic variances from daily returns over the past year (Paper, Section VI.C).
    Returns the performance of the MVP excess returns and the ex post betas."""
    rets, bpv, bmn, tos = {}, {}, {}, {}
    prev = prev_ret = None
    for me, g in df[df[model].notna() & df["d2"].notna()].groupby("month_end"):
        if len(g) * MVP_CAP < 1 or me not in s2m.index:
            continue
        b = g[model].to_numpy()
        w = mvp_weights(b, float(s2m[me]), np.maximum(g["d2"].to_numpy(), 1e-8))
        rn = g["ret_next"].to_numpy()
        rets[me] = float(np.nansum(w * rn)) - rf_next.get(me, np.nan)
        bp_hat = float(w @ b)
        bpv[me] = realized_beta(w, g["y"].to_numpy())
        bmn[me] = bpv[me] - bp_hat                                       # hedged with -bp_hat in the market
        cur = pd.Series(w, index=g["sec_id"].to_numpy())
        cur = cur[cur > 1e-10]
        tos[me] = turnover(prev, prev_ret, cur)
        prev, prev_ret = cur, pd.Series(rn, index=g["sec_id"].to_numpy())
    r = pd.Series(rets).sort_index()
    r.index = r.index + pd.offsets.MonthEnd(1)
    to = pd.Series(tos).sort_index()
    to.index = r.index
    b1, b2 = pd.Series(bpv).dropna(), pd.Series(bmn).dropna()
    out = performance(r, to)
    out.update({"beta_pv": b1.mean(), "t_beta_pv": b1.mean() / newey_west_se(b1.to_numpy(), 11),
                "beta_mn": b2.mean(), "t_beta_mn": b2.mean() / newey_west_se(b2.to_numpy(), 11)})
    return out, r
