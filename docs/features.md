# Feature builder (layer 3)

`scripts/07_build_features.py` turns the canonical tables into one model panel per market:
`data/features/<market>/panel.parquet`, one row per stock-month *t* that passes the sample filters.
Code: `src/features/` (build.py orchestrates; grid.py sums; accounting.py; transform.py; industry.py).

## Columns

| Column | Meaning |
|---|---|
| sec_id, month_end | stock and month *t* |
| industry | US: Fama-French 48 from SIC; Japan: GICS industry. Dummies are made by the model step |
| 33 ranked predictors | 3 historical betas + 30 characteristics, winsorized, ranked within the month, mapped to (-1, 1), missing values imputed |
| dfy | default spread at *t* (raw) |
| y | realized beta over months t+1..t+12 (the target) |
| target_end | end of month t+12, the date y becomes known (used for the 12-month embargo) |
| w | market cap at *t* (training and evaluation weight) |
| ret_next | return in month t+1 (portfolio tests) |
| n_imputed | number of characteristics imputed in the row |
| has_target | y is available: rows used for training and forecast-error evaluation (F12) |
| price_ok | unadjusted price >= $5 at *t* (US robustness sample, F13) |
| raw_* | unranked historical betas, size, momentum, IVOL, short-term reversal, unadjusted price (benchmarks, portfolio sorts) |

## Definitions

Target (Paper): sum(r_i r_M) / sum(r_M^2) over the daily log excess returns of months t+1..t+12.
Historical betas (Paper): OLS with intercept on excess returns, data up to the end of month *t*.
Both are computed from per stock-month sums (n, sum x, sum y, sum x^2, sum xy), so every window
is an exact regression.

| Predictor | Definition (Table 1) and our data |
|---|---|
| OLS_3M_D, OLS_1Y_D | daily excess returns, last 3 / 12 months; at least 40 / 150 days |
| OLS_5Y_M | monthly excess returns, the full last 60 months (F11) |
| AGE | log years since first listing (US: first CRSP name date; Japan: IPO date, else first return) |
| AT | log total assets |
| BM | log(book equity / market equity); book equity = Fama-French (SE + deferred taxes - preferred) |
| CAPTURN | log(sales / lagged total assets) |
| DIVPAY | dividends / net income |
| EP_COVAR, EP_VAR | slope on the market's E/P, and log std, of monthly E/P over 36 months (at least 24); E/P = income before extraordinary items / market equity |
| FINLEV | log(total assets / market equity) |
| FXDCOS | log((SG&A + R&D + advertising) / sales) |
| INVEST | total assets / lagged total assets - 1 |
| NOA | (operating assets - operating liabilities) / total assets (Hirshleifer et al. 2004) |
| OPACCR | (change in non-cash working capital - depreciation) / total assets |
| OPLEV | log((COGS + SG&A) / market value of total assets) (Novy-Marx 2011) |
| PPE | change in PP&E / lagged total assets |
| PROF, ROA, ROE | gross profit / book equity; income before extraordinary items / total assets; / book equity |
| RON | operating income after depreciation / lagged net operating assets |
| SALESTOASSETS, SALESTOPRICE, SGATOSALES | log ratios of sales to assets, sales to market equity, SG&A to sales |
| ILLIQ, TO | abs(monthly return) / monthly traded value; log monthly traded value |
| IVOL | log std of daily residuals from the FF3 model within month *t* (at least 15 days) |
| ME | log market equity |
| MOM, INTERMOM, LTREV, STREV | compounded excess return over months t-11..t-1, t-11..t-6, t-35..t-12, and month *t* |
| RELPRC | month-end price / highest daily price over the last 12 months |
| DFY | Moody's Baa - Aaa yield |

Accounting values come from the latest fiscal year with available_date <= *t* (period end + 4 months).

## Sample filters (Paper, after Cosemans et al. 2016)

In the universe at *t*; book equity >= 0; sales > 0; traded value > 0; returns available for month
*t* and the 36 months before; all three historical betas available; market cap known (F14).

## Choices (copy into methods_log.md)

| # | Choice | Reason |
|---|---|---|
| F1 | Target needs at least 126 trading days | agreed; keeps stocks that delist after some months |
| F2 | Minimum observations: 40 days (3M), 150 days (1Y), 36 months (5Y), 15 days (IVOL), 24 months (E/P) | the paper gives windows, not minimums |
| F3 | Log returns floored at -99.99% (D16) | -100% delistings have no log |
| F4 | Imputation in rank space after ranking (Freyberger et al. 2024); expanding window before 60 months exist; values clipped to [-1, 1]; fewer than 100 complete rows -> 0 | agreed; avoids the paper's use of future months in the first block |
| F5 | Historical betas are ranked like the characteristics | agreed; "all firm characteristics" (TO VERIFY) |
| F6 | Missing R&D, advertising, taxes payable = 0; missing COGS = sales - GP; missing SG&A = GP - operating income - D&A | standard practice; coverage of these items is low |
| F7 | Accounting data older than 24 months is treated as missing | stops stale reports from being carried forward |
| F8 | Japan panel starts January 1996 | agreed; traded value (a filter) starts in 1996 |
| F9 | US risk-free = 3-month T-bill (FRED DTB3), as in the paper | agreed; replaces the FF 1-month rate (D4) |
| F10 | Japan industries: GICS (63 codes in the panel) instead of FF48 | Bloomberg gives no SIC; D11 |
| F11 | OLS_5Y_M needs all 60 monthly returns (was 36) | agreed 5 Dec: "5-year window" + "complete information on historical betas"; removes ~370 young US stocks a month |
| F12 | Rows without a realized beta stay in the panel, flagged has_target = False, and are excluded from training and forecast-error evaluation only | Paper requires realized betas; deleting the rows would let portfolio tests know which stocks survive (look-ahead) |
| F14 | Market cap must be known at *t* | it is the training and evaluation weight; removes 211 Japanese stock-months |
| F13 | Robustness sample: unadjusted price >= $5 at month t (US), flag price_ok | not in the paper; brings the US to ~1,900 stocks a month, near the paper's ~1,806; key tables are repeated on it |

## Leakage tests (`tests/test_features.py`)

- Every input dated after June 1996 is changed; all features (and targets ending by then) up to June 1996 must be identical. They are.
- A deliberate leak (momentum from the next 12 months) is planted; the same check must detect it. It does.
- A jump in total assets for fiscal 1994 must appear in April 1995, not before.

## Panels (5 Dec 2026, after F11-F13; desktop run with all factors)

US, March 1970 to December 2019 (diagnostic counts, stocks a month with a target): current filters
2,695; with the full 60 months (F11) 2,329; price >= $5 robustness sample 1,909 (paper: ~1,806).
Japan, January 1996 to December 2024: 1,481 a month with F11. Correlation of the 1-year historical
beta with next year's realized beta: US 0.60, Japan 0.64. Exact figures: printout of 07_build_features.py.
