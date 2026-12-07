# Benchmarks and evaluation (layer 5)

Code: `src/models/benchmarks.py`, `src/evaluation/`. Scripts: `10_build_benchmarks.py`, `11_evaluate.py`.
Tests: `tests/test_benchmarks.py` (no look-ahead, track true betas), `tests/test_evaluation.py`
(optimizers checked against a numerical solver; DM and MCS pick the better model).

## Benchmarks (Paper, supplement Section A; HYBRID dropped)

| Name | Definition |
|---|---|
| ols_5y_m, ols_1y_d | Rolling OLS, from the panel (`raw_ols_*`) |
| ewma_s, ewma_l | 1-year daily WLS, exponential weights with half-life 1/3 and 2/3 of 252 days |
| bsw | 1-year daily OLS, stock returns winsorized to [-2, +4] x market return (Welch 2022) |
| vasicek | ols_1y_d shrunk to the VW cross-sectional mean; phi = s2_prior / (se2 + s2_prior) |
| karolyi | Same, toward the VW mean of the stock's FF48 industry (industries with < 5 stocks: vasicek) |
| fama_french | 100 size x beta portfolios at t (NYSE size breakpoints in the US), equal-weighted daily returns in t+1, 1-year portfolio betas (>= 150 days) |
| long_memo | FI(0.4) forecast of monthly realized betas, averaged over t+1..t+12, deviations from the stock's 60-month mean |

## Decisions

| # | Decision | Type |
|---|---|---|
| E1 | EWMA window = 252 trading days; whole-month sums discounted by trading days since each month end | CHOICE |
| E2 | Shrinkage priors: VW mean and VW variance of ols_1y_d in the month (industry for Karolyi); se2 from the 1-year regression | Paper |
| E3 | Fama-French: Japan size breakpoints from the whole universe (no NYSE equivalent) | CHOICE |
| E4 | LONG-MEMO: filter truncated at 60 lags, missing months set to the mean, >= 12 realized betas | CHOICE |
| E5 | Statistical sample: test-year rows with a target and a forecast from every model | Paper |
| E6 | DM and MCS per month across stocks (paper: "fraction of months"); DM standard error robust to heteroscedasticity across stocks, since Newey-West lags have no ordering across stocks. A full-sample DM on the monthly loss series (NW 11 lags) is also reported | CHOICE |
| E7 | MCS: Hansen et al. (2011) T_max, 90%, 200 bootstrap draws of stocks per month | Paper / CHOICE |
| E8 | Hedging error: 12-month compounded excess returns of stock and market from monthly returns | Paper |
| E9 | Anomaly hedging (Table 4): ME, BM, ILLIQ deciles; BM and ILLIQ sorted on the ranked (imputed) values | CHOICE |
| E10 | MOM / IVOL / BAB strategies: value-weighted legs; hedge = minus the predicted long-short beta | CHOICE (weighting not stated) |
| E11 | Investable: market cap above the 20th percentile of NYSE (US) / universe (Japan) | Paper / CHOICE |
| E12 | MVP: single-factor covariance, 0 <= w <= 5%, fully invested; variances from the past year of daily returns | Paper |
| E13 | Turnover = one-way, against weights drifted by returns; cost 10 bp one-way, charged on both sides; break-even cost reported | CHOICE |
| E14 | Robustness: first / second half of the test period; US price >= $5 | Paper / CHOICE |
