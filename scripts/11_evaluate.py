"""Step 11: evaluation. Statistical tests (VW MSE, MAE, hedging errors, Diebold-Mariano, model
confidence set) and economic tests (market-neutral anomaly hedging, MOM / IVOL / BAB strategies,
minimum-variance portfolios, with Sharpe ratio, drawdown, turnover and transaction costs).
Writes CSV tables to outputs/tables/<market>/. Needs 09 and 10 done.

Main specification: ML models with level betas (config.BETA_INPUT = "level", M10) -> tables without
a suffix, e.g. accuracy.csv. Robustness: the first run with ranked betas -> *_rankbeta.csv, and the
US sample with price >= $5 -> *_price_ok.csv.

Edit the settings below, then press Run."""
from _bootstrap import ROOT  # noqa: F401
from src.evaluation.run import TABLES, run

MARKETS = ["jp", "us"]
FAST = False                    # True = evaluate the fast-check forecasts (pipeline check only)
ROBUSTNESS = True               # ranked-beta run (both markets) and US price >= $5

f = "_fast" if FAST else ""
for market in MARKETS:
    run(market, suffix="_lvl" + f, label=f)                                  # main
    if ROBUSTNESS:
        run(market, suffix=f, label=f + "_rankbeta")                         # ranked betas (first run)
        if market == "us":
            run(market, suffix="_lvl" + f, sample="price_ok", label=f)       # price >= $5
print("done; tables in", TABLES)
