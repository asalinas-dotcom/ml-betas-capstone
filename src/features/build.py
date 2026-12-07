"""Layer 3: canonical tables -> model panel (one row per stock-month t that passes the filters).

Everything at month t uses data up to the end of month t only, except the target, which uses
months t+1..t+12 and carries target_end so the training split can enforce the 12-month embargo.

Run:  scripts/07_build_features.py
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config
from src.data.io import read_table, table_path
from src.data.schema import month_end
from src.features import grid as gr
from src.features.accounting import fiscal_characteristics
from src.features.industry import sic_to_ff48
from src.features.transform import impute, winsorize_rank

log = logging.getLogger(__name__)


def _lagged_window(a: np.ndarray, first_lag: int, last_lag: int) -> np.ndarray:
    """Sum over months t-last_lag..t-first_lag."""
    k = last_lag - first_lag + 1
    s = gr.window_sum(a, k)
    out = np.full_like(s, np.nan)
    out[first_lag:] = s[: s.shape[0] - first_lag] if first_lag else s
    return out


def _cum_excess(logx: np.ndarray, avail: np.ndarray, first_lag: int, last_lag: int) -> np.ndarray:
    """Compounded excess return over months t-last_lag..t-first_lag; missing if any month is missing."""
    s = _lagged_window(logx, first_lag, last_lag)
    n = _lagged_window(avail, first_lag, last_lag)
    return np.where(n == last_lag - first_lag + 1, np.expm1(s), np.nan)


def build(market: str) -> pd.DataFrame:
    s = config.SAMPLE[market]
    sec = read_table(market, "securities")
    uni = read_table(market, "universe")
    mon = read_table(market, "monthly")
    fund = read_table(market, "fundamentals")
    md = read_table(market, "market_daily")
    mm = read_table(market, "macro_monthly").set_index("month_end")
    fac = read_table(market, "factors_daily") if table_path(market, "factors_daily").exists() else None
    if fac is None:
        log.warning("no daily factors for %s: IVOL will be missing (imputed)", market)

    months = pd.date_range(pd.Timestamp(s["data_start"]) + pd.offsets.MonthEnd(0), s["data_end"], freq="ME")
    G = gr.Grid(months, uni["sec_id"].astype(str).unique())
    log.info("grid: %d months x %d stocks", G.T, G.N)

    # ---- daily data -> monthly sums -> historical betas, target, IVOL
    daily = read_table(market, "daily_returns")
    daily["sec_id"] = daily["sec_id"].astype(str)
    daily = daily[daily["sec_id"].isin(G.secs)]
    st = gr.daily_month_stats(daily, md, fac, config.LOG_RET_FLOOR)
    del daily
    st["sec_id"] = st["sec_id"].astype(str)
    A = {c: G.to_grid(st, c, fill=0.0) for c in ["n", "sx", "sy", "sxx", "sxy", "ln", "lxx", "lxy"]}
    feats = {}
    for name, (k, freq, nmin) in config.HIST_BETAS.items():
        if freq != "D":
            continue
        w = {c: gr.window_sum(A[c], k) for c in ["n", "sx", "sy", "sxx", "sxy"]}
        b = gr.ols_slope(w["n"], w["sx"], w["sy"], w["sxx"], w["sxy"])
        feats[name] = np.where(w["n"] >= nmin, b, np.nan)
    h = config.TARGET_MONTHS
    fn, fxx, fxy = (gr.forward_sum(A[c], h) for c in ("ln", "lxx", "lxy"))
    with np.errstate(invalid="ignore", divide="ignore"):
        target = np.where((fn >= config.TARGET_MIN_DAYS) & (fxx > 0), fxy / fxx, np.nan)
    if "ivar" in st:
        iv, ivn = G.to_grid(st, "ivar"), G.to_grid(st, "ivn", fill=0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            feats["ivol"] = np.where((ivn >= config.IVOL_MIN_DAYS) & (iv > 0), 0.5 * np.log(iv), np.nan)
    else:
        feats["ivol"] = np.full((G.T, G.N), np.nan)
    del A, st, fn, fxx, fxy

    # ---- monthly data
    mon = mon.assign(sec_id=mon["sec_id"].astype(str))
    ret = G.to_grid(mon, "ret")
    mcap = G.to_grid(mon, "mcap")
    prc = G.to_grid(mon, "prc_unadj") if "prc_unadj" in mon.columns else np.full((G.T, G.N), np.nan)
    dvol = G.to_grid(mon, "dvol")
    rf_m = mm["rf"].reindex(months).fillna(0.0).to_numpy()[:, None]
    mkt_m = mm["mkt"].reindex(months).to_numpy()[:, None]
    avail = np.isfinite(ret).astype(float)
    logx = np.where(avail > 0, np.log1p(np.clip(ret, config.LOG_RET_FLOOR, None)) - np.log1p(rf_m), 0.0)

    # OLS_5Y_M: monthly excess returns, 60-month window
    k5, _, n5 = config.HIST_BETAS["ols_5y_m"]
    y5 = np.where(avail > 0, ret - rf_m, 0.0)
    x5 = np.where(avail > 0, mkt_m - rf_m, 0.0)
    w = [gr.window_sum(v, k5) for v in (avail, x5, y5, x5 * x5, x5 * y5)]
    feats["ols_5y_m"] = np.where(w[0] >= n5, gr.ols_slope(*w), np.nan)

    # technical indicators (Table 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        feats["me"] = np.where(mcap > 0, np.log(mcap), np.nan)
        feats["to"] = np.where(dvol > 0, np.log(dvol), np.nan)
        feats["illiq"] = np.where(dvol > 0, np.abs(ret) / dvol, np.nan)
    feats["strev"] = ret - rf_m
    feats["mom"] = _cum_excess(logx, avail, 1, 11)        # months t-11..t-1 ("month 12 to month 2")
    feats["intermom"] = _cum_excess(logx, avail, 6, 11)   # months t-11..t-6 ("month 12 to month 7")
    feats["ltrev"] = _cum_excess(logx, avail, 12, 35)     # months t-35..t-12 ("month 36 to month 13")
    px_close, px_high = G.to_grid(mon, "px_close"), G.to_grid(mon, "px_high")
    hi12 = pd.DataFrame(px_high).rolling(12, min_periods=1).max().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        feats["relprc"] = np.where(hi12 > 0, px_close / hi12, np.nan)
    hist_ok = gr.window_sum(avail, config.HISTORY_MONTHS + 1) == config.HISTORY_MONTHS + 1
    ret_next = np.full_like(ret, np.nan)
    ret_next[:-1] = ret[1:]
    del px_close, px_high, hi12, logx, y5, x5, w

    # ---- rows: all universe stock-months (earlier months feed the 36-month E/P windows); the
    # panel period is cut after the E/P step
    p0 = pd.Timestamp(config.PANEL_START[market])
    p1 = pd.Timestamp(s["universe_end"])
    uni = uni.assign(sec_id=uni["sec_id"].astype(str))
    rows = uni[uni["month_end"].between(months[0], p1)].reset_index(drop=True)
    i, j = G.pos(rows["sec_id"], rows["month_end"])
    panel = rows[["sec_id", "month_end", "industry"]].copy()
    for name, a in feats.items():
        panel[name] = a[i, j]
    panel["y"] = target[i, j]
    panel["target_end"] = panel["month_end"] + pd.offsets.MonthEnd(h)
    panel["w"] = mcap[i, j]
    panel["ret_next"] = ret_next[i, j]
    panel["raw_prc"] = prc[i, j]
    panel["_ret"], panel["_dvol"], panel["_hist"] = ret[i, j], dvol[i, j], hist_ok[i, j]
    del feats, target, ret, mcap, dvol, ret_next, hist_ok, prc

    # ---- accounting (latest fiscal year available by month t, no older than FUND_MAX_AGE_MONTHS)
    fc = fiscal_characteristics(fund.assign(sec_id=fund["sec_id"].astype(str)))
    fc = fc.sort_values("available_date").astype({"available_date": "datetime64[ns]"})
    panel = panel.astype({"month_end": "datetime64[ns]"}).sort_values("month_end")
    panel = pd.merge_asof(panel, fc.drop(columns=["period_end"]).assign(period_end=fc["period_end"]),
                          left_on="month_end", right_on="available_date", by="sec_id", direction="backward")
    stale = (panel["month_end"] - panel["period_end"]).dt.days > config.FUND_MAX_AGE_MONTHS * 30.5
    acc_cols = [c for c in fc.columns if c not in ("sec_id", "period_end", "available_date")]
    panel.loc[stale, acc_cols] = np.nan
    mc = np.exp(panel["me"])
    with np.errstate(invalid="ignore", divide="ignore"):
        panel["bm"] = np.log(panel["be"].where(panel["be"] > 0) / mc)
        panel["finlev"] = np.log(panel["at_raw"].where(panel["at_raw"] > 0) / mc)
        mva = panel["at_raw"] - panel["be"] + mc                 # market value of total assets
        panel["oplev"] = np.log((panel["opcost"] / mva).where(lambda v: v > 0))
        panel["salestoprice"] = np.log(panel["sale"].where(panel["sale"] > 0) / mc)
    panel = _earnings_price(panel)
    first = sec.assign(sec_id=sec["sec_id"].astype(str)).set_index("sec_id")["ipo_date"]
    yrs = (panel["month_end"] - panel["sec_id"].map(first)).dt.days / 365.25
    panel["age"] = np.log(yrs.clip(lower=1 / 12))
    panel["dfy"] = panel["month_end"].map(mm["dfy"])
    panel = panel[panel["month_end"].between(p0, p1)].reset_index(drop=True)
    if market == "us":
        panel["industry"] = sic_to_ff48(panel["industry"])

    # ---- sample filters (Paper, following Cosemans et al. 2016)
    n0 = len(panel)
    keep = (panel["be"] >= 0) & (panel["sale"] > 0) & (panel["_dvol"] > 0) & panel["_ret"].notna() \
        & panel["_hist"].astype(bool) & (panel["w"] > 0)       # F14: market cap known (it is the weight)
    for b in config.HIST_BETAS:
        keep &= panel[b].notna()
    panel = panel[keep].reset_index(drop=True)
    log.info("filters: %s of %s universe stock-months kept (%.1f%%)", f"{len(panel):,}", f"{n0:,}",
             100 * len(panel) / max(n0, 1))

    # ---- raw copies for benchmarks and portfolio tests, then winsorize, rank, impute
    for c in ["ols_3m_d", "ols_1y_d", "ols_5y_m", "me", "mom", "ivol", "strev"]:
        panel[f"raw_{c}"] = panel[c]
    miss = panel[config.CHARACTERISTICS].isna().mean().sort_values(ascending=False)
    log.info("missing before imputation (share of rows): %s",
             ", ".join(f"{c} {v:.1%}" for c, v in miss.items() if v > 0))
    panel = winsorize_rank(panel, config.RANKED)
    panel, n_imp = impute(panel, config.CHARACTERISTICS)
    panel["n_imputed"] = n_imp.values
    # Paper: "complete information on ... realized betas". Agreed: a mask, not a deletion. Rows
    # without a target stay (portfolio tests must not know which stocks survive) but are left out
    # of training and of the forecast-error evaluation.
    panel["has_target"] = panel["y"].notna()
    # Robustness sample (not in the paper): price >= $5 at month t (US; Japan has no price column)
    panel["price_ok"] = panel["raw_prc"] >= config.MIN_PRICE_ROBUST
    keep_cols = (["sec_id", "month_end", "industry"] + config.RANKED + ["dfy", "y", "has_target", "target_end",
                 "w", "ret_next", "n_imputed", "price_ok"] + [c for c in panel.columns if c.startswith("raw_")])
    panel = panel[keep_cols].sort_values(["month_end", "sec_id"]).reset_index(drop=True)

    out = config.FEATURES / market
    out.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out / "panel.parquet", index=False)
    log.info("wrote %s: %s rows, %s months, target available for %.1f%%", out / "panel.parquet",
             f"{len(panel):,}", panel["month_end"].nunique(), 100 * panel["y"].notna().mean())
    return panel


def _earnings_price(panel: pd.DataFrame) -> pd.DataFrame:
    """Monthly E/P = income before extraordinary items / market equity; the market's E/P is total
    income over total market equity. EP_VAR: log std of the firm's E/P over 36 months; EP_COVAR:
    slope of the firm's E/P on the market's E/P over 36 months (at least EP_MIN months)."""
    mc = np.exp(panel["me"])
    panel["_ep"] = panel["ib"] / mc
    both = panel["_ep"].notna()
    mkt_ep = panel[both].groupby("month_end")["ib"].sum() / mc[both].groupby(panel.loc[both, "month_end"]).sum()
    months = pd.DatetimeIndex(sorted(panel["month_end"].unique()))
    G = gr.Grid(months, panel["sec_id"].unique())
    y = G.to_grid(panel, "_ep")
    x = mkt_ep.reindex(months).to_numpy()[:, None] * np.ones((1, G.N))
    ok = np.isfinite(y) & np.isfinite(x)
    y0, x0 = np.where(ok, y, 0.0), np.where(ok, x, 0.0)
    W = config.EP_WINDOW
    n, sx, sy, sxx, sxy, syy = (gr.window_sum(v, W) for v in (ok.astype(float), x0, y0, x0 * x0, x0 * y0, y0 * y0))
    with np.errstate(invalid="ignore", divide="ignore"):
        var_y = (syy - sy * sy / n) / (n - 1)
        ep_var = np.where((n >= config.EP_MIN) & (var_y > 0), 0.5 * np.log(var_y), np.nan)
        ep_cov = np.where(n >= config.EP_MIN, gr.ols_slope(n, sx, sy, sxx, sxy), np.nan)
    i, j = G.pos(panel["sec_id"], panel["month_end"])
    panel["ep_var"], panel["ep_covar"] = ep_var[i, j], ep_cov[i, j]
    return panel.drop(columns=["_ep"])
