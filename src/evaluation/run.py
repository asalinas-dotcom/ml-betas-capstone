"""Evaluation driver: reads the panel and every forecast file, writes the result tables to
outputs/tables/<market>/ (CSV). Run by scripts/10_evaluate.py.

Samples (fixed before looking at results):
  statistical tests   test-year rows with a 12-month target and a forecast from every model
  anomaly hedging     all test-year rows with forecasts (Table 4; no target needed to form portfolios)
  anomaly / MVP       investable rows: market cap above the 20th percentile of NYSE stocks (US) or
                      of the TOPIX universe (Japan, CHOICE), as in the paper's Section VI.B-C
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config
from src.data.io import read_table, table_path
from src.evaluation import portfolios as pf
from src.evaluation import stats as st
from src.features import grid as gr
from src.models.benchmarks import BENCHMARKS
from src.models.run import combine

log = logging.getLogger(__name__)
TABLES = config.OUTPUTS / "tables"
INVESTABLE_PCT = 0.20     # Paper: 20th percentile of NYSE market caps (Japan: of the universe, CHOICE)
ORDER = BENCHMARKS + ["lm", "enet", "rf", "gbrt", "nn1", "nn2", "nn3", "nn4", "nn5"]


def load_forecasts(market: str, suffix: str = "") -> dict[str, pd.DataFrame]:
    out = {}
    for name in ORDER:
        file = name if name in BENCHMARKS else name + suffix
        p = config.FORECASTS / market / f"{file}.parquet"
        d = config.FORECASTS / market / file
        if d.is_dir() and any(d.glob("*.parquet")) and (not p.exists() or p.stat().st_mtime < max(
                q.stat().st_mtime for q in d.glob("*.parquet"))):
            combine(market, file)
        if p.exists():
            f = pd.read_parquet(p)
            f["sec_id"] = f["sec_id"].astype(str)
            out[name] = f
        elif name not in BENCHMARKS:
            log.info("%s: no forecasts for %s, skipped", market, file)
    return out


def _forward_12m(market: str, panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compounded excess returns over months t+1..t+12 for the stock (months it is listed) and the
    market (hedging errors, Table 3)."""
    m = read_table(market, "monthly", columns=["sec_id", "month_end", "ret"])
    m["sec_id"] = m["sec_id"].astype(str)
    mm = read_table(market, "macro_monthly").set_index("month_end")
    months = pd.DatetimeIndex(sorted(mm.index))
    G = gr.Grid(months, panel["sec_id"].unique())
    m = m[m["sec_id"].isin(G.secs)]
    r = G.to_grid(m, "ret")
    rf = mm["rf"].reindex(months).to_numpy()
    lr = np.log1p(np.clip(np.nan_to_num(r), -0.9999, None))
    lf = np.where(np.isfinite(r), np.log1p(rf)[:, None], 0.0)          # rf only for listed months
    Ri = np.exp(gr.forward_sum(lr, 12)) - np.exp(gr.forward_sum(lf, 12))
    lm = np.log1p(mm["mkt"].reindex(months).to_numpy())[:, None]
    lmf = np.log1p(rf)[:, None]
    Rm = np.exp(gr.forward_sum(lm, 12)) - np.exp(gr.forward_sum(lmf, 12))
    i, j = G.pos(panel["sec_id"], panel["month_end"])
    return Ri[i, j], Rm[i, 0]


def _investable(market: str, panel: pd.DataFrame) -> np.ndarray:
    if market == "us":
        uni = read_table(market, "universe", columns=["sec_id", "month_end", "exchange"])
        uni["sec_id"] = uni["sec_id"].astype(str)
        ex = panel[["sec_id", "month_end"]].merge(uni, on=["sec_id", "month_end"], how="left")["exchange"]
        ref = panel["raw_me"].where((ex == "NYSE").to_numpy())
    else:
        ref = panel["raw_me"]
    cut = ref.groupby(panel["month_end"].to_numpy()).quantile(INVESTABLE_PCT)
    return (panel["raw_me"] > panel["month_end"].map(cut)).to_numpy()


def _market_series(market: str):
    """Next-month market excess return and risk-free rate (indexed by the formation month t), and the
    variance of daily market excess returns over the past year (indexed by t)."""
    mm = read_table(market, "macro_monthly").set_index("month_end").sort_index()
    mkt_next = (mm["mkt"] - mm["rf"]).shift(-1)
    rf_next = mm["rf"].shift(-1)
    md = read_table(market, "market_daily").set_index("date").sort_index()
    x = md["mkt"] - md["rf"].fillna(0)
    me = x.index + pd.offsets.MonthEnd(0)
    g = pd.DataFrame({"s": x.groupby(me).sum(), "q": (x ** 2).groupby(me).sum(), "n": x.groupby(me).size()})
    w = g.rolling(12).sum()
    s2m = (w["q"] - w["s"] ** 2 / w["n"]) / (w["n"] - 1)
    factors = (mm["mkt"] - mm["rf"]).rename("mktrf").to_frame()     # CAPM even without factor files
    if table_path(market, "factors_monthly").exists():
        f = read_table(market, "factors_monthly").set_index("month_end").sort_index()
        factors = f.combine_first(factors)
    else:
        log.warning("%s: factors_monthly missing; only CAPM alphas", market)
    return mkt_next, rf_next, s2m, factors


def run(market: str, suffix: str = "", sample: str = "all", label: str | None = None) -> dict[str, pd.DataFrame]:
    """suffix: forecast-folder suffix of the ML models ("", "_lvl", "_fast", "_lvl_fast").
    sample = "all" or "price_ok" (US robustness: price >= $5). label: suffix of the output tables
    (default: suffix)."""
    lo, hi = config.TEST_YEARS[market]
    keep = ["sec_id", "month_end", "y", "has_target", "w", "ret_next", "price_ok", "bm", "illiq",
            "raw_me", "raw_mom", "raw_ivol"]     # ranked predictors dropped: names clash with benchmarks
    panel = pd.read_parquet(config.FEATURES / market / "panel.parquet", columns=keep)
    panel["sec_id"] = panel["sec_id"].astype(str)
    panel = panel[panel["month_end"].dt.year.between(lo, hi)].reset_index(drop=True)
    if sample == "price_ok":
        panel = panel[panel["price_ok"]].reset_index(drop=True)
    fc = load_forecasts(market, suffix)
    models = [m for m in ORDER if m in fc]
    for m in models:
        panel = panel.merge(fc[m].rename(columns={"beta_hat": m}), on=["sec_id", "month_end"], how="left")
    have = panel[models].notna().all(axis=1)
    # restrict to the months covered by every model (e.g. a partial fast run covers one test year)
    covered = panel.loc[have, "month_end"].unique()
    panel = panel[panel["month_end"].isin(covered)].reset_index(drop=True)
    have = panel[models].notna().all(axis=1)
    panel["r_i12"], panel["r_m12"] = _forward_12m(market, panel)
    dest = TABLES / market
    dest.mkdir(parents=True, exist_ok=True)
    tag = f"{suffix if label is None else label}{'' if sample == 'all' else '_' + sample}"
    res = {}

    # ------------------------------------------------------------ statistical (Tables 2, 3, C)
    s = panel[have & panel["has_target"]].copy()
    s["wn"] = s["w"] / s.groupby("month_end")["w"].transform("sum")
    log.info("%s: %d models, %d months, %d stock-months in the statistical sample",
             market, len(models), s["month_end"].nunique(), len(s))
    acc = st.accuracy_table(s, models)
    mid = s["month_end"].sort_values().iloc[len(s) // 2]
    halves = {"first_half": s[s["month_end"] <= mid], "second_half": s[s["month_end"] > mid]}
    for k, h in halves.items():
        acc[f"vw_mse_{k}"] = st.accuracy_table(h, models)["vw_mse"]
    res["accuracy"] = acc
    for loss in ("se", "she"):
        mcs, better = st.monthly_tests(s, models, loss)
        res[f"mcs_{loss}"], res[f"dm_better_{loss}"] = mcs.to_frame(), better

    # ------------------------------------------------------------ economic (Tables 4-6)
    mkt_next, rf_next, s2m, factors = _market_series(market)
    e = panel[have].copy()
    hed = {m: pf.anomaly_hedging(e, m, {"ME": "raw_me", "BM": "bm", "ILLIQ": "illiq"}) for m in models}
    res["anomaly_hedging"] = pd.concat(hed, names=["model"])

    inv = e[_investable(market, e)].copy()
    ws = pd.read_parquet(config.FEATURES / market / "window_stats.parquet")
    ws["sec_id"] = ws["sec_id"].astype(str)
    inv = inv.merge(ws, on=["sec_id", "month_end"], how="left")
    perf, mvp, mvp_r = {}, {}, {}
    for m in models:
        perf[m] = pf.anomaly_performance(inv, m, mkt_next, factors)
        b = inv[m]
        with np.errstate(invalid="ignore", divide="ignore"):   # residual variance of y - b x (centered)
            inv["d2"] = (inv["syy"] - 2 * b * inv["sxy"] + b ** 2 * inv["sxx"]
                         - (inv["sy"] - b * inv["sx"]) ** 2 / inv["n"]) / (inv["n"] - 1)
        mvp[m], mvp_r[m] = pf.min_variance(inv, m, s2m, rf_next, mkt_next)
        log.info("%s %s: economic tests done", market, m)
    res["anomaly_performance"] = pd.concat(perf, names=["model"])
    res["min_variance"] = pd.DataFrame(mvp).T
    res["min_variance_returns"] = pd.DataFrame(mvp_r)

    for k, v in res.items():
        v.to_csv(dest / f"{k}{tag}.csv", float_format="%.6g")
    log.info("%s: tables written to %s", market, dest)
    return res
