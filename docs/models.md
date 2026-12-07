# Models (layer 4)

`scripts/08_time_models.py` times one fit of each model at its most expensive grid point on the
largest training window and extrapolates to all test years. `scripts/09_run_models.py` runs
everything and writes `outputs/forecasts/<market>/<model>.parquet` (sec_id, month_end, beta_hat),
one yearly file plus a .json (chosen parameters, number of fits, seconds, rows) per model and year.
Code: `src/models/` (data.py: design matrix, weights, splits; estimators.py; run.py).

## Split (Paper: 9 years training, 1 validation, refit yearly; strict 12-month embargo)

For test year Y the model is fitted with information up to 31 Dec Y-1: validation = year Y-2,
training = years Y-11..Y-3, only rows with a target (has_target). `check_embargo` asserts that no
fitting row has target_end after the information date; a test plants a leaky split and the check
must fail. Test years: US 1981-2019 (39 refits), Japan 2007-2024 (18 refits).

## Inputs

81 predictors in the US (33 ranked + DFY + 47 FF48 dummies); Japan 33 + DFY + GICS dummies.
LM adds DFY interactions with the 33 firm predictors (Paper, supplement eq. B1; dummies not
interacted) and uses the training sample only. Weights: market cap, normalised within each month.

## Grids (fixed 5 Dec 2026, before any result; Table A1 gives ranges)

| Model | Grid |
|---|---|
| ENet | alpha: 20 log-spaced values 1e-4..1; l1_ratio {1, 0.5, 0} (paper p = 0, 0.5, 1); ridge via sklearn Ridge |
| RF | depth {2,4,6,8,10} x max_features {20,30,40}; 500 trees; validation read at {10,25,50,100,200,300,500} trees |
| GBRT | sklearn HistGradientBoosting; depth {1..5} x learning rate {0.01,0.05,0.1}; up to 500 trees, best count on validation |
| NN1 | 32 ReLU units, batch norm, input dropout 0.1, Adam, batch 1,000, 100 epochs, patience 25, learning rate halved after 5 flat epochs; grid L1 {1e-5,1e-3} x lr {1e-3,1e-2} with one seed, then 10 seeds averaged |

## Choices (copy into methods_log.md)

| # | Choice | Reason |
|---|---|---|
| M1 | First test year 1981 (US), 2007 (Japan) | strict embargo; the paper starts Dec 1979 |
| M2 | Value weights normalised within each month | each month counts equally |
| M3 | Discrete grids above | Table A1 gives ranges only |
| M4 | Histogram gradient boosting | same method, binned; minutes instead of hours |
| M5 | NN tuned with one seed, final model averages 10 seeds | the paper's 10-seed ensemble at a fraction of the tuning cost |
| M6 | NN trained on the standardised target, converted back | without it the network spends its first epochs learning that betas average 1 |
| M7 | Elastic-net convergence warnings are counted and logged, never hidden | lesson from Project A |
| M8 | NN_2 to NN_5 included | agreed condition met: timing run 5 Dec, full grids ~13 h, NN_2-5 add ~2.4 h |
| M9 | US runs with 8 parallel workers (14 exhausted memory) | results are unaffected, only run time |

## Timing run (desktop, 5 Dec 2026; upper bound, every grid point priced at the most expensive)

| | LM | ENet | RF | GBRT | NN_1 | NN_2-5 | Total |
|---|---|---|---|---|---|---|---|
| US (39 refits, 332,723 training rows max) | 0.0 h | 0.2 h | 7.0 h | 1.8 h | 0.4 h | 1.8 h | 11.1 h |
| Japan (18 refits, 192,469 rows max) | 0.0 h | 0.1 h | 2.0 h | 1.4 h | 0.1 h | 0.6 h | 4.2 h |

## Smoke test (Japan, test year 2015, fast grids, 5 Dec 2026; not a result)

VW MSE: OLS_1Y_D 0.0291, RF 0.0222, GBRT 0.0235, ENet 0.0245, NN1 0.0272, LM 0.0307.
| M10 | Diagnostic after the first full run: benchmarks match the paper's Table 2 closely in the US (OLS_1Y_D, BSW, LONG-MEMO within 1 pp of the paper's gains) but the ML models do not (RF -2.7% vs the paper's -20%; LM +10.6% vs -5.7%). Suspected cause: ranking the historical betas removes their level and scale (the paper ranks "firm characteristics" and lists the betas as a separate group used for a heterogeneous autoregressive structure). Switch `config.BETA_INPUT` ("rank" / "level"); level forecasts are saved under `<model>_lvl`. Checked with `scripts/12_check_beta_input.py` (fast grids, all test years): level betas improve every model in both markets (US: LM +10.6% -> -1.6%, ENet +1.6% -> -17.1%, RF +3.0% -> -11.9%, NN1 +1.0% -> -8.6% vs OLS_1Y_D; Japan: ENet -18.7% -> -24.7%, RF -12.4% -> -18.1%). Decision: level betas are the main specification (full re-run, forecasts in `<model>_lvl`); the ranked-beta run is reported as robustness (`*_rankbeta.csv`). This choice was made after seeing test-period results and is disclosed as such | CHOICE (post hoc, disclosed) |
