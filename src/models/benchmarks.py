"""The 9 benchmark beta estimators (Paper, supplement Section A and Table A1; HYBRID dropped, agreed).

All are computed for every panel row (stock-month t) from data up to the end of month t and saved
in the same format as the ML forecasts: outputs/forecasts/<market>/<name>.parquet.

  ols_5y_m, ols_1y_d   rolling OLS (already in the panel as raw_ols_*)
  ewma_s, ewma_l       1-year daily WLS, exponential weights, half-life 1/3 and 2/3 of the window
  bsw                  1-year daily OLS on returns winsorized to [-2, +4] x market return (Welch 2022)
  vasicek, karolyi     ols_1y_d shrunk to the value-weighted cross-sectional (industry) mean
  fama_french          100 size-beta portfolios, 1-year daily post-ranking portfolio betas
  long_memo            FI(0.4) forecast of each stock's monthly realized betas (Becker et al. 2021)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config
from src.data.io import read_table
from src.data.schema import month_end
from src.features import grid as gr

log = logging.getLogger(__name__)

WINDOW_DAYS = 252                       # CHOICE: one year = 252 trading days for the EWMA half-lives
HALF_LIVES = {"ewma_s": WINDOW_DAYS / 3, "ewma_l": 2 * WINDOW_DAYS / 3}   # Paper: 1/3 and 2/3 of the window
LONG_MEMO_D = 0.4                       # Paper: FI(0.4)
LONG_MEMO_LAGS = 60                     # CHOICE: truncation of the fractional filter (5 years of months)
LONG_MEMO_MIN = 12                      # CHOICE: months of realized betas needed
KAROLYI_MIN = 5                         # CHOICE: smaller industries fall back to the Vasicek prior
BENCHMARKS = ["ols_5y_m", "ols_1y_d", "ewma_s", "ewma_l", "bsw", "vasicek", "karolyi", "fama_french", "long_memo"]


def _daily_sums(daily, md, months, G):
    """Per stock-month sums for the benchmarks, one year of daily data at a time."""
    m = md.set_index("date").sort_index()
    x = (m["mkt"] - m["rf"]).rename("x")
    rf = m["rf"].fillna(0).rename("rf")
    pos = pd.Series(np.arange(len(m)), index=m.index, name="pos")          # trading-day position
    me_pos = pos.groupby(month_end(pd.Series(pos.index, index=pos.index))).max()   # last trading day of each month
    lam = {k: 0.5 ** (1.0 / h) for k, h in HALF_LIVES.items()}
    cols = ["n", "sx", "sy", "sxx", "sxy", "syy", "syb", "sxyb"] + \
        [f"{k}_{c}" for k in HALF_LIVES for c in ("w", "wx", "wy", "wxx", "wxy")]
    A = {c: np.zeros((G.T, G.N)) for c in cols}
    years = daily["date"].dt.year
    for yr in np.unique(years):
        d = daily.loc[years == yr, ["sec_id", "date", "ret"]].join(x, on="date").join(rf, on="date").join(pos, on="date")
        d = d.dropna(subset=["ret", "x"])
        d["y"] = d["ret"] - d["rf"]
        d["month_end"] = month_end(d["date"])
        lo, hi = np.minimum(-2 * d["x"], 4 * d["x"]), np.maximum(-2 * d["x"], 4 * d["x"])
        d["yb"] = d["y"].clip(lo, hi)                                         # slope winsorizing (Welch 2022)
        age = d["month_end"].map(me_pos).to_numpy() - d["pos"].to_numpy()    # trading days before month end
        f = {"n": 1.0, "sx": d["x"], "sy": d["y"], "sxx": d["x"] ** 2, "sxy": d["x"] * d["y"], "syy": d["y"] ** 2,
             "syb": d["yb"], "sxyb": d["x"] * d["yb"]}
        for k in HALF_LIVES:
            w = lam[k] ** age
            f.update({f"{k}_w": w, f"{k}_wx": w * d["x"], f"{k}_wy": w * d["y"], f"{k}_wxx": w * d["x"] ** 2,
                      f"{k}_wxy": w * d["x"] * d["y"]})
        t = pd.DataFrame({c: (np.full(len(d), v) if np.isscalar(v) else np.asarray(v)) for c, v in f.items()})
        t["sec_id"], t["month_end"] = d["sec_id"].to_numpy(), d["month_end"].to_numpy()
        s = t.groupby(["sec_id", "month_end"], observed=True).sum().reset_index()
        i, j = G.pos(s["sec_id"], s["month_end"])
        ok = (i >= 0) & (j >= 0)
        for c in cols:
            A[c][i[ok], j[ok]] += s[c].to_numpy()[ok]
    # month-end trading-day positions on the grid, to discount whole months in the EWMA windows
    D = me_pos.reindex(months).ffill().fillna(0).to_numpy()
    return A, D


def _ewma(A, D, key, k=12):
    """Exponentially weighted OLS over the last k months; each month's sums are already weighted
    relative to its own last trading day, so they are discounted by the trading days since then."""
    lam = 0.5 ** (1.0 / HALF_LIVES[key])
    S = {c: np.zeros_like(A["n"]) for c in ("w", "wx", "wy", "wxx", "wxy")}
    T = A["n"].shape[0]
    for lag in range(k):
        disc = np.ones(T)
        disc[lag:] = lam ** (D[lag:] - D[:T - lag])
        for c in S:
            a = np.zeros_like(A["n"])
            a[lag:] = A[f"{key}_{c}"][:T - lag]
            S[c] += disc[:, None] * a
    return gr.ols_slope(S["w"], S["wx"], S["wy"], S["wxx"], S["wxy"])


def _prior(df: pd.DataFrame, keys: list[str]) -> tuple[pd.Series, pd.Series, pd.Series]:
    g = df.groupby(keys)
    wsum = g["w"].transform("sum")
    mean = (df["w"] * df["b"]).groupby([df[k] for k in keys]).transform("sum") / wsum
    var = (df["w"] * (df["b"] - mean) ** 2).groupby([df[k] for k in keys]).transform("sum") / wsum
    n = g["b"].transform("size")
    return mean, var, n


def _fama_french(panel, daily, md, is_nyse, G):
    """100 size-beta portfolios formed at each month end t (size deciles on NYSE breakpoints, then
    beta deciles of ols_1y_d within each size decile); equal-weighted daily returns over month t+1;
    each portfolio's beta from the last 12 months of its post-ranking daily returns; assigned to
    the stocks in that portfolio at t."""
    p = panel[["sec_id", "month_end", "raw_me", "raw_ols_1y_d"]].copy()
    p["nyse"] = is_nyse
    def deciles(g):
        bp = np.nanpercentile(g.loc[g["nyse"], "raw_me"], np.arange(10, 100, 10)) if g["nyse"].any() \
            else np.nanpercentile(g["raw_me"], np.arange(10, 100, 10))
        return pd.Series(np.searchsorted(bp, g["raw_me"].to_numpy()), index=g.index)
    p["sz"] = p.groupby("month_end", group_keys=False).apply(deciles, include_groups=False)
    p["bt"] = p.groupby(["month_end", "sz"])["raw_ols_1y_d"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) if len(s) >= 10 else 0)
    p["port"] = (p["sz"] * 10 + p["bt"]).astype(int)
    # daily returns of month t+1 carry the portfolio formed at t
    d = daily[["sec_id", "date", "ret"]].copy()
    d["form"] = month_end(d["date"]) - pd.offsets.MonthEnd(1)
    d = d.merge(p[["sec_id", "month_end", "port"]].rename(columns={"month_end": "form"}), on=["sec_id", "form"])
    pr = d.groupby(["date", "port"])["ret"].mean().reset_index()
    m = md.set_index("date")
    pr["x"] = pr["date"].map(m["mkt"] - m["rf"])
    pr["y"] = pr["ret"] - pr["date"].map(m["rf"].fillna(0))
    pr["month_end"] = month_end(pr["date"])
    pr = pr.dropna(subset=["x", "y"])
    pr["xx"], pr["xy"] = pr["x"] ** 2, pr["x"] * pr["y"]
    s = pr.groupby(["port", "month_end"]).agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"),
                                              sxx=("xx", "sum"), sxy=("xy", "sum")).reset_index()
    s["sec_id"] = s["port"].astype(str)
    PG = gr.Grid(G.months, s["sec_id"].unique())
    W = {c: gr.window_sum(PG.to_grid(s, c, fill=0.0), 12) for c in ("n", "sx", "sy", "sxx", "sxy")}
    pb = np.where(W["n"] >= 150, gr.ols_slope(W["n"], W["sx"], W["sy"], W["sxx"], W["sxy"]), np.nan)
    i, j = PG.pos(p["port"].astype(str), p["month_end"])
    ok = (i >= 0) & (j >= 0)
    out = np.full(len(p), np.nan)
    out[ok] = pb[i[ok], j[ok]]
    return out


def _long_memo(lxx, lxy, ln):
    """Monthly realized betas (no intercept, log excess returns, like the target); FI(d) forecasts of
    the next 12 months, averaged. Deviations from the stock's mean over the last 60 months."""
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where((ln >= 10) & (lxx > 0), lxy / lxx, np.nan)
    T, N = b.shape
    ok = np.isfinite(b).astype(float)
    cnt = gr.window_sum(ok, LONG_MEMO_LAGS)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = gr.window_sum(np.nan_to_num(b), LONG_MEMO_LAGS) / cnt
    c = np.ones(LONG_MEMO_LAGS + 1)
    for k in range(1, LONG_MEMO_LAGS + 1):
        c[k] = c[k - 1] * (k - 1 - LONG_MEMO_D) / k
    pi = -c[1:]                                         # b_t - mu = sum_k pi_k (b_{t-k} - mu) + e_t
    # all lags are measured against the stock's mean at the forecast month t (missing months = the mean)
    def lagged(lag):                                    # deviation of month t - lag from the mean at t
        v = np.full((T, N), np.nan)
        v[lag:] = b[: T - lag] if lag else b
        return np.where(np.isfinite(v), v - mu, 0.0)
    fc = []                                             # fc[h-1] = forecast deviation for month t + h
    for h in range(1, 13):
        f = np.zeros((T, N))
        for k in range(1, LONG_MEMO_LAGS + 1):
            src = h - k                                 # month t + src
            val = fc[src - 1] if src >= 1 else (lagged(-src) if -src < LONG_MEMO_LAGS else None)
            if val is not None:
                f += pi[k - 1] * val
        fc.append(f)
    out = mu + np.mean(fc, axis=0)
    return np.where(cnt >= LONG_MEMO_MIN, out, np.nan)


def build(market: str) -> dict[str, pd.DataFrame]:
    s = config.SAMPLE[market]
    panel = pd.read_parquet(config.FEATURES / market / "panel.parquet")
    panel["sec_id"] = panel["sec_id"].astype(str)
    md = read_table(market, "market_daily")
    months = pd.date_range(pd.Timestamp(s["data_start"]) + pd.offsets.MonthEnd(0), s["data_end"], freq="ME")
    G = gr.Grid(months, panel["sec_id"].unique())
    daily = read_table(market, "daily_returns")
    daily["sec_id"] = daily["sec_id"].astype(str)
    daily = daily[daily["sec_id"].isin(G.secs)]

    A, D = _daily_sums(daily, md, months, G)
    W = {c: gr.window_sum(A[c], 12) for c in ("n", "sx", "sy", "sxx", "sxy", "syy", "syb", "sxyb")}
    b1 = gr.ols_slope(W["n"], W["sx"], W["sy"], W["sxx"], W["sxy"])
    with np.errstate(invalid="ignore", divide="ignore"):
        sxx_c = W["sxx"] - W["sx"] ** 2 / W["n"]
        sxy_c = W["sxy"] - W["sx"] * W["sy"] / W["n"]
        syy_c = W["syy"] - W["sy"] ** 2 / W["n"]
        se2 = np.maximum(syy_c - b1 * sxy_c, 0) / (W["n"] - 2) / sxx_c       # squared standard error of ols_1y_d
    grids = {"ewma_s": _ewma(A, D, "ewma_s"), "ewma_l": _ewma(A, D, "ewma_l"),
             "bsw": gr.ols_slope(W["n"], W["sx"], W["syb"], W["sxx"], W["sxyb"]), "_se2": se2}
    st = gr.daily_month_stats(daily, md, None, config.LOG_RET_FLOOR)
    st["sec_id"] = st["sec_id"].astype(str)
    grids["long_memo"] = _long_memo(*(G.to_grid(st, c, fill=0.0) for c in ("lxx", "lxy", "ln")))
    del A, st

    i, j = G.pos(panel["sec_id"], panel["month_end"])
    # 12-month daily window sums at each panel row, for the idiosyncratic variances of the MVP tests
    ws = pd.DataFrame({"sec_id": panel["sec_id"], "month_end": panel["month_end"],
                       **{c: W[c][i, j] for c in ("n", "sx", "sy", "sxx", "sxy", "syy")}})
    ws.to_parquet(config.FEATURES / market / "window_stats.parquet", index=False)
    out = pd.DataFrame({"sec_id": panel["sec_id"], "month_end": panel["month_end"],
                        "ols_5y_m": panel["raw_ols_5y_m"], "ols_1y_d": panel["raw_ols_1y_d"]})
    for k in ("ewma_s", "ewma_l", "bsw", "long_memo"):
        out[k] = grids[k][i, j]
    se2_p = grids["_se2"][i, j]

    # shrinkage: Vasicek (whole cross-section) and Karolyi (industry)
    df = pd.DataFrame({"b": out["ols_1y_d"], "w": panel["w"], "month_end": panel["month_end"],
                       "ind": panel["industry"]})
    mv, vv, _ = _prior(df, ["month_end"])
    mk_, vk, nk = _prior(df, ["month_end", "ind"])
    phi_v = vv / (se2_p + vv)
    out["vasicek"] = phi_v * out["ols_1y_d"] + (1 - phi_v) * mv
    use = nk >= KAROLYI_MIN
    phi_k = vk / (se2_p + vk)
    out["karolyi"] = np.where(use, phi_k * out["ols_1y_d"] + (1 - phi_k) * mk_, out["vasicek"])

    # Paper: size deciles on NYSE breakpoints (US, exchange at month t). CHOICE (Japan): breakpoints
    # from the whole TOPIX universe.
    if market == "us":
        uni = read_table(market, "universe")[["sec_id", "month_end", "exchange"]]
        uni["sec_id"] = uni["sec_id"].astype(str)
        ex = panel[["sec_id", "month_end"]].merge(uni, on=["sec_id", "month_end"], how="left")["exchange"]
        is_nyse = (ex == "NYSE").to_numpy()
    else:
        is_nyse = np.ones(len(panel), bool)
    out["fama_french"] = _fama_french(panel, daily, md, is_nyse, G)

    dest = config.FORECASTS / market
    dest.mkdir(parents=True, exist_ok=True)
    res = {}
    for b in BENCHMARKS:
        f = out[["sec_id", "month_end", b]].rename(columns={b: "beta_hat"})
        f.to_parquet(dest / f"{b}.parquet", index=False)
        res[b] = f
        log.info("%s %s: %.1f%% of panel rows have a forecast", market, b, 100 * f["beta_hat"].notna().mean())
    return res
