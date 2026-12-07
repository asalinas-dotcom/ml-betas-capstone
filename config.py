"""Single source of every parameter in the project.

Every setting carries one label:
  Paper     - taken from Drobetz, Hollstein, Otto and Prokopczuk (2025, JFQA), main text or supplement
  CHOICE    - our decision, with the reason; logged in docs/methods_log.md
  TO VERIFY - provisional; must be checked before results are produced

This file currently holds the DATA section. Model and evaluation settings are added later.
"""
import os
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW_WRDS = DATA / "raw" / "wrds"            # CRSP / Compustat extracts (parquet). Never in git (licence).
RAW_BBG = DATA / "raw" / "bloomberg"        # Bloomberg Excel files as downloaded. Never in git (licence).
RAW_PUBLIC = DATA / "raw" / "public"        # FRED and Ken French files (free, but kept out of git too)
CANON = DATA / "canonical"                  # layer 2: canonical tables, one folder per market (parquet)
CLEAN = DATA / "clean"                      # unified clean dataset, both markets, CSV (submitted with the project)

# Your WRDS login, read from the WRDS_USERNAME environment variable so it is not stored in the code.
# Unset: the wrds package asks for it on the first connection (step 04 only).
WRDS_USERNAME = os.environ.get("WRDS_USERNAME") or None

# ----------------------------------------------------------------------------- samples
SAMPLE = {
    "us": {
        # Paper: sample March 1970 - December 2020. CHOICE: data from 1965 so the first months
        # have the 5 years of monthly returns that OLS_5Y_M needs.
        "data_start": "1965-01-01",
        "data_end": "2020-12-31",
        "universe_start": "1970-03-31",
        "universe_end": "2019-12-31",       # last forecast month (Paper); its target needs 2020
    },
    "jp": {
        # CHOICE: TOPIX membership in Bloomberg starts in 1995; returns from 1990 give the 5-year history.
        "data_start": "1990-01-01",
        "data_end": "2025-12-31",
        "universe_start": "1995-01-31",
        "universe_end": "2024-12-31",       # last forecast month; its target needs 2025
    },
}

# ----------------------------------------------------------------------------- universe filters
CRSP_SHRCD = (10, 11)        # Paper: common stocks
CRSP_EXCHCD = (1, 2, 3)      # Paper: NYSE, AMEX, NASDAQ

# ----------------------------------------------------------------------------- timing
FUND_LAG_MONTHS = 4          # Paper: accounting data usable 4 months after fiscal year-end

# ----------------------------------------------------------------------------- Compustat-CRSP link
# Paper: Compustat matched to CRSP (the CCM link is the standard). CHOICE: our WRDS account has no
# CCM licence, so "auto" uses the CCM link table if it was downloaded and otherwise matches the
# 8-digit CUSIP of Compustat's annual file to CRSP's header CUSIP, then to historical CUSIPs
# (ncusip) for firms still unmatched. The match rate is logged by load_wrds.
COMPUSTAT_LINK = "auto"      # "auto" | "ccm" | "cusip"

# ----------------------------------------------------------------------------- CRSP delisting
# CHOICE: when CRSP has a delisting code for a performance-related delisting (500, 520, 551-574,
# 580, 584) but no delisting return, use -30% (Shumway 1997). Other missing delisting returns -> 0.
DELIST_PERF_CODES = {500, 520, *range(551, 575), 580, 584}
DELIST_MISSING_PERF_RET = -0.30

# ----------------------------------------------------------------------------- market and risk-free
# CHOICE (US): market = CRSP value-weighted index incl. dividends (crsp.dsi.vwretd), the closest
# match to the paper's value-weighted market of all CRSP stocks.
# Paper: risk-free = 3-month T-bill. US: FRED DTB3, converted like Japan's (yield x days / 365);
# the Fama-French 1-month rate is used only if DTB3 is missing.
US_RF_FRED = "DTB3"
# CHOICE (JP): market = value-weighted return of the TOPIX universe, weights = previous month-end
# market cap drifted with returns within the month (buy-and-hold); TOPIX total return as a check.
# CHOICE (JP): risk-free = 3-month Japanese T-bill yield (GJTB3MO Index), converted to a daily
# rate as yield x calendar days since the previous trading day / 365.
JP_RF_TICKER = "GJTB3MO Index"
# TO VERIFY: GJTB3MO starts July 1992. Before that we carry its first value backwards. It only
# affects the pre-1995 history window of the historical betas; replace with JY0003M or a BOJ series
# when available.
JP_RF_BACKFILL = True

# ----------------------------------------------------------------------------- Bloomberg -> Compustat names
# CHOICE: canonical accounting columns use Compustat mnemonics because the paper is built on them.
BBG_TO_COMPUSTAT = {
    "BS_TOT_ASSET": "at",
    "SALES_REV_TURN": "sale",
    "TOT_COMMON_EQY": "ceq",
    "BS_PFD_EQY": "pstk",
    "MINORITY_NONCONTROLLING_INTEREST": "mib",
    "BS_DEFERRED_TAX_LIABILITIES": "txditc",
    "NET_INCOME": "ni",
    "IS_INC_BEF_XO_ITEM": "ib",
    "GROSS_PROFIT": "gp",
    "IS_COG_AND_SERVICES_SOLD": "cogs",
    "IS_SGA_EXPENSE": "xsga",
    "IS_RD_EXPEND": "xrd",
    "IS_ADVERTISING_EXPENSE": "xad",
    "IS_OPER_INC": "oiadp",
    "CF_DEPR_AMORT": "dp",
    "CF_DVD_PAID": "dvc",          # Bloomberg reports it as a negative cash flow; loader takes abs()
    "BS_NET_FIX_ASSET": "ppent",
    "BS_CUR_ASSET_REPORT": "act",
    "BS_CASH_NEAR_CASH_ITEM": "che",
    "BS_CUR_LIAB": "lct",
    "BS_ST_BORROW": "dlc",
    "BS_LT_BORROW": "dltt",
    "BS_TAXES_PAYABLE": "txp",
    "BS_TOT_LIAB2": "lt",
}
# Order of the fields in the Bloomberg fundamentals template (04d_fundamentals_all.xlsx, sheet 'fields').
BBG_FUND_FIELDS = list(BBG_TO_COMPUSTAT)

# Compustat items pulled from comp.funda (same names as the canonical columns, plus extras for book equity).
COMPUSTAT_ITEMS = ["at", "sale", "ceq", "seq", "pstk", "pstkrv", "pstkl", "mib", "txditc", "ni", "ib",
                   "gp", "cogs", "xsga", "xrd", "xad", "oiadp", "dp", "dvc", "ppent", "act", "che",
                   "lct", "dlc", "dltt", "txp", "lt"]
ACCOUNTING_COLS = list(BBG_TO_COMPUSTAT.values())   # canonical accounting columns, both markets

# ----------------------------------------------------------------------------- Bloomberg file names
BBG_FILES = {
    "jp": {
        "memberships": "memberships.xlsx",          # sheets JP_1995-2004, JP_2005-2014, JP_2015-2024
        "membership_sheet_prefix": "JP_",
        "reference": "JP_reference.xlsx",
        "tri_daily": "JP_TOT_RETURN_D_b*.xlsx",
        "mcap_monthly": "JP_CUR_MKT_CAP_M.xlsx",     # millions of yen
        "turnover_monthly": "JP_TURNOVER_M.xlsx",    # yen (converted to millions by the loader)
        "fundamentals": "JP_FUND_all.xlsx",          # millions of yen
        "market_series": "market_series.xlsx",
    },
}

# ----------------------------------------------------------------------------- public downloads
FRED_SERIES = ["BAA", "AAA", "DTB3"]  # Paper: DFY = Moody's Baa - Aaa yield; DTB3 = 3-month T-bill (US rf)
# CHOICE: the same US default spread is used as the macro state variable for Japan.
FRENCH_JAPAN_FILES = {                 # Ken French data library, Japan region (USD returns, %)
    "ff3_daily": "Japan_3_Factors_Daily_CSV.zip",
    "ff3_monthly": "Japan_3_Factors_CSV.zip",
    "ff5_monthly": "Japan_5_Factors_CSV.zip",
}
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_SIC48 = "Siccodes48.zip"       # Paper: Fama-French (1997) 48 industries from SIC codes

# ============================================================================ FEATURES (layer 3)
FEATURES = DATA / "features"

# Target. Paper: realized beta over months t+1..t+12 from daily continuously compounded (log)
# excess returns, sum(r_i r_M) / sum(r_M^2).
TARGET_MONTHS = 12
TARGET_MIN_DAYS = 126            # CHOICE (agreed): half a year of daily returns
LOG_RET_FLOOR = -0.9999          # CHOICE (D16): -100% delisting returns floored before taking logs

# Historical betas. Paper: OLS with intercept on excess returns. Minimum observations: CHOICE.
HIST_BETAS = {                   # name: (months in window, frequency, minimum observations)
    "ols_3m_d": (3, "D", 40),
    "ols_1y_d": (12, "D", 150),
    "ols_5y_m": (60, "M", 60),   # agreed: a full 5 years ("complete information on historical betas")
}
IVOL_MIN_DAYS = 15               # CHOICE: days needed in the month for the FF3 residual volatility
EP_WINDOW, EP_MIN = 36, 24       # Paper: EP_VAR / EP_COVAR over 3 years; CHOICE: at least 24 months
FUND_MAX_AGE_MONTHS = 24         # CHOICE: accounting data older than 24 months (period end) is treated as missing
HISTORY_MONTHS = 36              # Paper: return in month t and the previous 36 months must exist
WINSOR = (0.005, 0.995)          # Paper: cross-sectional winsorizing
IMPUTE_WINDOW = 60               # Paper: Freyberger et al. (2024), 60-month blocks
# CHOICE (agreed): imputation in rank space after ranking, as Freyberger et al. do. CHOICE: before
# 60 months exist, an expanding window is used (the paper imputes the first 60 months jointly,
# which would use future data); imputed values are clipped to [-1, 1].
IMPUTE_MIN_COMPLETE = 100        # CHOICE: fewer complete rows than this -> missing ranks set to 0 (the median)

# Sample start for the panel (first month t). Paper: March 1970 (US). CHOICE (agreed): Japan
# January 1996, the first month with traded value (needed for the dollar-volume filter).
PANEL_START = {"us": "1970-03-31", "jp": "1996-01-31"}
# Robustness sample (not in the paper; agreed 5 Dec): stocks priced at least $5 at month t (US only).
MIN_PRICE_ROBUST = 5.0

CHARACTERISTICS = [              # Paper, Table 1 (30 firm characteristics)
    "age", "at", "bm", "capturn", "divpay", "ep_covar", "ep_var", "finlev", "fxdcos", "invest",
    "noa", "opaccr", "oplev", "ppe", "prof", "roa", "roe", "ron", "salestoassets", "salestoprice",
    "sgatosales",
    "illiq", "intermom", "ivol", "ltrev", "me", "mom", "relprc", "strev", "to",
]
RANKED = list(HIST_BETAS) + CHARACTERISTICS   # 33 firm-level predictors, ranked to (-1, 1)
# How the 3 historical betas enter the ML models. The paper ranks "all firm characteristics" (Table 1
# lists the betas as a separate group, "predictors based on sample estimates of beta", meant to give a
# heterogeneous autoregressive structure). "rank": betas ranked like the characteristics (first run,
# F-decision 1); "level": betas as levels, winsorized cross-sectionally at WINSOR. Main specification:
# "level" (M10, decided after the diagnostic in scripts/12); the "rank" run is kept as a robustness result.
BETA_INPUT = "level"

# ============================================================================ MODELS (layer 4)
OUTPUTS = ROOT / "outputs"
FORECASTS = OUTPUTS / "forecasts"          # one parquet per market and model: sec_id, month_end, beta_hat
N_JOBS = 14                                # measured on the desktop: 14 workers = 1.77x of 8

# Rolling split. Paper: 9 years training, 1 year validation, refit once a year. Embargo (CHOICE,
# strict): a model used for forecasts in year Y only sees rows whose target is known by the end of
# year Y-1 (target_end <= Dec Y-1), so validation = year Y-2 and training = years Y-11..Y-3.
TRAIN_YEARS, VALID_YEARS = 9, 1
TEST_YEARS = {"us": (1981, 2019), "jp": (2007, 2024)}

# CHOICE: value weights normalised within each month, so every month counts equally.
WEIGHT_NORMALISE_BY_MONTH = True

# Grids. Table A1 gives ranges; these discrete points are CHOICES fixed on 5 Dec 2026, before any result.
GRIDS = {
    "enet": {"alpha": [float(a) for a in np.logspace(-4, 0, 20)],
             "l1_ratio": [1.0, 0.5, 0.0]},          # Paper's p = 0 (lasso), 0.5, 1 (ridge) -> sklearn l1_ratio = 1 - p
    "rf": {"max_depth": [2, 4, 6, 8, 10], "max_features": [20, 30, 40], "n_estimators": 500,
           "eval_trees": [10, 25, 50, 100, 200, 300, 500]},
    "gbrt": {"max_depth": [1, 2, 3, 4, 5], "learning_rate": [0.01, 0.05, 0.1], "max_iter": 500},
    "nn": {"l1": [1e-5, 1e-3], "lr": [1e-3, 1e-2]},
}
# Neural networks. Paper (supplement): ReLU, batch normalisation, L1 penalty, input dropout 0.1,
# batch 1,000, 100 epochs, early stopping with patience 25, learning-rate shrinkage, 10 seeds.
NN_ARCH = {"nn1": [32], "nn2": [32, 16], "nn3": [32, 16, 8], "nn4": [32, 16, 8, 4], "nn5": [32, 16, 8, 4, 2]}
NN_RUN = ["nn1", "nn2", "nn3", "nn4", "nn5"]   # agreed: NN_2-5 if the timing allows; it does (08: +2.4 h)
NN_TRAIN = {"batch": 1000, "epochs": 100, "patience": 25, "dropout": 0.1, "seeds": 10,
            "lr_factor": 0.5, "lr_patience": 5}
# CHOICE: the NN grid is tuned with one seed per point; the chosen point is then trained with all 10 seeds.
MODELS = ["lm", "enet", "rf", "gbrt"] + NN_RUN
