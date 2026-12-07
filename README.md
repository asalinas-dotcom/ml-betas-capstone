# Estimating Stock Market Betas via Machine Learning: US Replication and Japan Application

AI for Finance capstone (Master in Finance, Prof. Josep Gisbert), Adrian Salinas, December 2026.

This repository replicates Drobetz, Hollstein, Otto and Prokopczuk (2025, *Journal of Financial and Quantitative
Analysis*) on US data and applies the same design to Japan. Machine-learning models (linear model, elastic net,
random forest, gradient-boosted trees, neural networks with 1 to 5 layers) forecast each stock's realized beta over
the next 12 months and are compared with nine classical beta estimators, statistically and in portfolios.

## Main results (out-of-sample)

| | United States, 1981-2019 | Japan, 2007-2024 |
|---|---|---|
| Best model (value-weighted MSE vs OLS_1Y_D) | Elastic net, -16.3% (DM t = -4.0) | Elastic net, -23.8% (DM t = -3.6) |
| Trees and networks | -10.9% to -14.8% | -18.2% to -20.3% |
| Best benchmark (LONG-MEMO) | -14.1% | -22.3% |
| BAB ex post beta, OLS_1Y_D vs machine learning | 0.43 vs -0.05 to 0.02 | 0.33 vs -0.07 to 0.04 |

All result tables are written to `outputs/tables/` by step 11. The paper is submitted separately.

## Data

The data are proprietary and are **not** included in this repository. US data come from CRSP and Compustat
(through Wharton Research Data Services, WRDS); Japanese data come from Bloomberg. Their licences do not allow
redistribution. The data are available to the course professor upon request.

| Market | Source | Access needed to rebuild |
|---|---|---|
| US | CRSP daily and monthly stock files, Compustat annual, Fama-French factors | WRDS account (downloaded by `scripts/04_download_wrds.py`; set the `WRDS_USERNAME` environment variable or enter it when asked) |
| Japan | TOPIX constituents, daily total-return index, annual fundamentals, JGB yield, USD/JPY | Bloomberg Excel exports, placed in `data/raw/bloomberg/` |
| Both | Default spread and T-bill (FRED), Japan factors (Kenneth French library) | Public, downloaded by `scripts/02_download_public.py` |

The tables in `outputs/tables/` are aggregate results (forecast errors, test statistics, portfolio returns), not
stock-level data.

## How to run

Python 3.11+ on Windows, macOS or Linux. Open the folder in VS Code, select the project `.venv` interpreter, and
run each script with **Run Python File**. Each script explains itself in its first lines; parameters live in
[`config.py`](config.py), each labelled as taken from the paper (`Paper`) or as a project decision (`CHOICE`).

| Step | Script | What it does | Run time |
|---|---|---|---|
| 0 | `00_setup.py` | Checks the interpreter, installs `requirements.txt` | minutes |
| 1 | `01_run_tests.py` | 34 automated tests (schema, look-ahead, embargo, optimizers) | 15 s |
| 2 | `02_download_public.py` | FRED series and Kenneth French factors | 1 min |
| 3 | `03_build_japan.py` | Bloomberg exports to canonical tables | 1 min |
| 4 | `04_download_wrds.py` | CRSP and Compustat extracts from WRDS | hours |
| 5 | `05_build_us.py` | WRDS extracts to canonical tables | minutes |
| 6 | `06_export_clean_csv.py` | Unified clean CSV files for both markets | minutes |
| 7 | `07_build_features.py` | Targets, 81 predictors, filters, imputation | minutes |
| 8 | `08_time_models.py` | Timing run used to plan the full run | ~15 min |
| 9 | `09_run_models.py` | All machine-learning models, every test year (resumable) | ~9 h on 14 cores |
| 10 | `10_build_benchmarks.py` | The nine benchmark estimators | ~4 min |
| 11 | `11_evaluate.py` | Accuracy, DM tests, model confidence sets, portfolio tests | ~8 min |
| 12 | `12_check_beta_input.py` | Diagnostic: ranked vs level historical betas (fast grids) | ~8 min |

Model runs are resumable: each test year is saved with a hash of its settings and skipped when re-run unchanged.

## Repository layout

```
config.py              all parameters (paths, samples, filters, grids)
src/data/              raw files -> canonical tables (same schema for both markets)
src/features/          targets, predictors, winsorizing, ranking, imputation
src/models/            rolling splits with embargo, estimators, run driver, benchmarks
src/evaluation/        statistical tests and portfolio tests
scripts/               numbered steps 00-12
tests/                 automated tests on synthetic data (no licensed data needed)
docs/                  decision logs: data D1-D16, features F1-F14, models M1-M10, evaluation E1-E14
outputs/tables/        result tables (CSV) written by step 11
```

## Validation without look-ahead

Each test year Y uses a model trained on Y-11 to Y-3, tuned on Y-2 and fixed at the end of Y-1; the code asserts
that no training or validation target ends after that date. Tests alter all data after a cut-off date and check
that no earlier feature, benchmark or target changes, and a planted leaky variable confirms the test can fail.
The tests run on synthetic data, so they work without access to the licensed data.

## Deviations from the paper

Listed with reasons in `docs/`. The main ones: the CRSP-Compustat link uses CUSIPs;
the US test period ends in 2019; the HYBRID benchmark is omitted; and the historical betas enter the models as
levels rather than ranks, a choice made after the first run and reported with both versions.

## AI use

An AI assistant (Claude, Anthropic) helped design the pipeline and write and test the code. The
modelling decisions, all estimations and the checks against the original paper were done by the author.
