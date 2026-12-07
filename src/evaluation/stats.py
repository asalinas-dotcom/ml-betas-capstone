"""Statistical evaluation of beta forecasts (Paper, Section V, Tables 2-3 and C-tables).

Losses are per stock-month; every summary is value-weighted within the month (weights sum to 1)
and then averaged over months.
  SE   = (beta_realized - beta_hat)^2                          (Table 2)
  AE   = |beta_realized - beta_hat|                            (Table C)
  SHE  = (R_i,t+12 - beta_hat * R_M,t+12)^2, 12-month excess   (Table 3, hedging error)

Pairwise Diebold-Mariano and the model confidence set are computed month by month across stocks,
as in the paper ("fraction of months in which ..."), and the DM test is also run on the full time
series of monthly loss differences.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.10            # Paper: 10% level, 90% model confidence sets (Becker et al. 2021)
MCS_BOOT = 200          # CHOICE: bootstrap draws per month (stocks resampled with replacement)
NW_LAGS_TS = 11         # Paper: 11 lags for overlapping 12-month outcomes


def newey_west_se(x: np.ndarray, lags: int) -> float:
    """Newey-West (1987) standard error of the mean of x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(max(s, 0) / n))


def nw_regression(y: np.ndarray, X: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and Newey-West t-statistics. X includes the constant."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    n = len(y)
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = (y - X @ b)[:, None] * X
    S = u.T @ u
    for k in range(1, min(lags, n - 1) + 1):
        G = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b, b / np.sqrt(np.diag(V))


def losses(df: pd.DataFrame, models: list[str]) -> dict[str, pd.DataFrame]:
    """Per stock-month losses for each model (columns = models)."""
    y = df["y"].to_numpy()[:, None]
    B = df[models].to_numpy()
    out = {"se": (y - B) ** 2, "ae": np.abs(y - B)}
    if {"r_i12", "r_m12"} <= set(df.columns):
        out["she"] = (df["r_i12"].to_numpy()[:, None] - B * df["r_m12"].to_numpy()[:, None]) ** 2
    return {k: pd.DataFrame(v, columns=models, index=df.index) for k, v in out.items()}


def monthly_means(L: pd.DataFrame, w: pd.Series, month: pd.Series) -> pd.DataFrame:
    """Value-weighted cross-sectional mean of each column, month by month."""
    num = L.mul(w, axis=0).groupby(month.to_numpy()).sum()
    return num.div(w.groupby(month.to_numpy()).sum(), axis=0)


def accuracy_table(df: pd.DataFrame, models: list[str], base: str = "ols_1y_d") -> pd.DataFrame:
    """Time-series averages of the monthly VW MSE, EW MSE, VW MAE and VW MSHE (x100), with the % change
    versus the base model and a full-sample DM t-statistic (NW, 11 lags) for MSE against the base."""
    L = losses(df, models)
    m, w = df["month_end"], df["wn"]
    rows = {}
    vw = {k: monthly_means(v, w, m) for k, v in L.items()}
    ew = monthly_means(L["se"], pd.Series(1.0, index=df.index), m)
    for mod in models:
        r = {"vw_mse": 100 * vw["se"][mod].mean(), "ew_mse": 100 * ew[mod].mean(),
             "vw_mae": 100 * vw["ae"][mod].mean()}
        if "she" in vw:
            r["vw_mshe"] = 100 * vw["she"][mod].mean()
        d = vw["se"][mod] - vw["se"][base]
        r["mse_vs_base_%"] = 100 * (vw["se"][mod].mean() / vw["se"][base].mean() - 1)
        r["dm_t_vs_base"] = d.mean() / newey_west_se(d.to_numpy(), NW_LAGS_TS) if mod != base else np.nan
        rows[mod] = r
    out = pd.DataFrame(rows).T
    out.attrs["months"] = vw["se"].shape[0]
    return out


def _monthly_dm(L: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Cross-sectional DM statistics within one month: t[j, l] = mean_w(L_j - L_l) / se.
    CHOICE: heteroscedasticity-robust standard error across stocks (the paper uses Newey-West with
    4 lags; across stocks there is no natural ordering for the lags)."""
    n, M = L.shape
    t = np.full((M, M), np.nan)
    for j in range(M):
        d = L[:, [j]] - L                                   # n x M
        dbar = w @ d
        se = np.sqrt((w ** 2) @ (d - dbar) ** 2 * n / max(n - 1, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            t[j] = dbar / se
    return t


def _monthly_mcs(L: np.ndarray, w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hansen, Lunde and Nason (2011) MCS with the T_max statistic; stocks resampled within the month.
    Returns a boolean vector: model in the 90% MCS."""
    n, M = L.shape
    C = rng.multinomial(n, np.full(n, 1.0 / n), size=MCS_BOOT).astype(float)   # B x n counts
    cw = C * w                                                                  # B x n
    boot = (cw @ L) / cw.sum(axis=1, keepdims=True)                             # B x M weighted means
    mean = w @ L
    alive = np.ones(M, bool)
    while alive.sum() > 1:
        idx = np.flatnonzero(alive)
        d = mean[idx] - mean[idx].mean()
        db = boot[:, idx] - boot[:, idx].mean(axis=1, keepdims=True)
        se = db.std(axis=0, ddof=1)
        se = np.where(se > 0, se, np.inf)
        t = d / se
        tb = ((db - d) / se).max(axis=1)                    # bootstrap T_max under the null
        p = (tb >= t.max()).mean()
        if p >= ALPHA:
            break
        alive[idx[np.argmax(t)]] = False
    return alive


def monthly_tests(df: pd.DataFrame, models: list[str], loss: str = "se", seed: int = 0):
    """Panel B of Tables 2-3: % of months each model is in the MCS, and % of months the column model
    is significantly better (DM, two-sided 10%) than the row model."""
    L = losses(df, models)[loss].to_numpy()
    rng = np.random.default_rng(seed)
    z = stats.norm.ppf(1 - ALPHA / 2)
    better = np.zeros((len(models), len(models)))
    in_mcs = np.zeros(len(models))
    months = 0
    for _, ix in df.groupby("month_end").indices.items():
        w = df["wn"].to_numpy()[ix]
        w = w / w.sum()
        Lm = L[ix]
        t = _monthly_dm(Lm, w)                              # t[j, l] < -z: model j better than l
        better += (t < -z).T                                # rows: l (row model), cols: j (column model)
        in_mcs += _monthly_mcs(Lm, w, rng)
        months += 1
    better = pd.DataFrame(100 * better / months, index=models, columns=models)
    mcs = pd.Series(100 * in_mcs / months, index=models, name="in_mcs_%")
    return mcs, better
