"""Step 10: the 9 benchmark beta estimators (OLS_5Y_M, OLS_1Y_D, EWMA_S, EWMA_L, BSW, VASICEK,
KAROLYI, FAMA-FRENCH, LONG-MEMO). Writes outputs/forecasts/<market>/<benchmark>.parquet and
data/features/<market>/window_stats.parquet (used by the minimum-variance portfolios).
Takes about a minute for Japan and a few minutes for the US; the US needs several GB of memory,
so run it when 09 is not running.

Press Run."""
from _bootstrap import ROOT  # noqa: F401
import config
from src.models.benchmarks import build

MARKETS = ["jp", "us"]

for market in MARKETS:
    build(market)
print("done; benchmark forecasts in", config.FORECASTS)
