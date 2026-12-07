# Data pipeline (layers 1 and 2)

Raw downloads become **canonical tables**: the same tables and columns for the US and Japan.
Everything after this point (features, models, evaluation) reads only the canonical tables.
Architecture board: https://claude.ai/artifact/WpFvpctuwvWp5EdPsg615Z

## Running it

Open each script in VS Code and press Run (interpreter: the project's `.venv`). Run them in order:

| Script | What it does | Writes to |
|---|---|---|
| `scripts/00_setup.py` | installs packages; moves `Data_Bloomberg` into `data/raw/bloomberg` | |
| `scripts/01_run_tests.py` | runs the tests (all must pass) | |
| `scripts/02_download_public.py` | FRED default spread, Ken French Japan factors | `data/raw/public/` |
| `scripts/03_build_japan.py` | Bloomberg files to canonical tables | `data/canonical/jp/` |
| `scripts/04_download_wrds.py` | CRSP, Compustat, link table, FF factors; resumable | `data/raw/wrds/` |
| `scripts/05_build_us.py` | WRDS extracts to canonical tables | `data/canonical/us/` |

Run 03 again after 02, so the Japanese tables pick up the default spread and the factors.
Nothing under `data/` goes in git.

## Canonical tables (`data/canonical/<market>/`)

| Table | Key | Columns |
|---|---|---|
| securities | sec_id | source_id, name, status, industry, sector, ipo_date (first listing date) |
| universe | sec_id, month_end | exchange, industry |
| daily_returns | sec_id, date | ret |
| monthly | sec_id, month_end | ret, px_close, px_high, mcap (millions), dvol (millions traded in the month); US also prc_unadj (CRSP price, for the $5 robustness sample) |
| fundamentals | sec_id, period_end | available_date, Compustat-named accounting items (millions) |
| market_daily | date | mkt, rf (Japan also mkt_topix) |
| macro_monthly | month_end | dfy, rf, mkt |
| factors_daily / factors_monthly | date / month_end | mktrf, smb, hml (+ rmw, cma monthly) |

`sec_id` is `US_<permno>` or `JP_<Bloomberg FIGI>`. `month_end` is always the calendar month-end.
`_manifest.json` in each folder records rows, date ranges and stock counts of every table.

## Bloomberg field to Compustat name

| Bloomberg | Compustat | Note |
|---|---|---|
| BS_TOT_ASSET | at | |
| SALES_REV_TURN | sale | |
| TOT_COMMON_EQY | ceq | |
| BS_PFD_EQY | pstk | often empty in Japan (treated as 0 in features) |
| MINORITY_NONCONTROLLING_INTEREST | mib | |
| BS_DEFERRED_TAX_LIABILITIES | txditc | empty in Japan |
| NET_INCOME | ni | |
| IS_INC_BEF_XO_ITEM | ib | |
| GROSS_PROFIT | gp | |
| IS_COG_AND_SERVICES_SOLD | cogs | 35% coverage; features use sale - gp when missing |
| IS_SGA_EXPENSE | xsga | ~50% coverage; features use gp - oiadp when missing |
| IS_RD_EXPEND | xrd | |
| IS_ADVERTISING_EXPENSE | xad | empty; dropped from FXDCOS |
| IS_OPER_INC | oiadp | |
| CF_DEPR_AMORT | dp | |
| CF_DVD_PAID | dvc | sign flipped (Bloomberg reports a cash outflow) |
| BS_NET_FIX_ASSET | ppent | |
| BS_CUR_ASSET_REPORT | act | |
| BS_CASH_NEAR_CASH_ITEM | che | |
| BS_CUR_LIAB | lct | |
| BS_ST_BORROW | dlc | |
| BS_LT_BORROW | dltt | |
| BS_TAXES_PAYABLE | txp | low coverage; treated as 0 when missing |
| BS_TOT_LIAB2 | lt | |

## Choices made in this layer (copy into methods_log.md)

| # | Choice | Reason |
|---|---|---|
| D1 | US data from 1965 | gives the 5-year history for the paper's March 1970 start |
| D2 | Japan: TOPIX month-end members 1995-2024, returns 1990-2025 | Bloomberg membership history starts in 1995 |
| D3 | CRSP missing delisting returns: -30% for performance codes, else 0 | Shumway (1997); the paper does not say |
| D4 | US market = CRSP value-weighted index (dsi.vwretd); rf = 3-month T-bill (FRED DTB3), FF 1-month rate only as fallback | Paper uses the 3-month T-bill (updated 5 Dec, see F9) |
| D5 | Japan market = own value-weighted TOPIX universe, buy-and-hold weights within the month; TOPIX total return before 1995 | same definition as the US; correlation with TOPIX TR 0.9992 |
| D6 | After December 2024 Japan weights use the last known members | the 2025 market return is needed for the last targets |
| D7 | Japan rf = 3-month T-bill yield x days/365; first value carried back before July 1992 | TO VERIFY: only affects the pre-1995 history window |
| D8 | Japan RELPRC levels from the total-return index | monthly prices could not be downloaded (Bloomberg account block) |
| D9 | Japan daily returns cleaned: 176 spike-and-reversal bad prints removed, 36 single-day gains above +200% set missing | Bloomberg index errors; report in `_return_corrections.csv` |
| D10 | Japan first listing date = IPO date, else first return date | the paper uses the first CRSP appearance |
| D11 | Industry: US SIC (to FF48 in features); Japan GICS, "Unknown" for 33% of stocks (mostly delisted) | Bloomberg does not classify dead firms |
| D12 | Same US default spread (Baa - Aaa) used for Japan | no Japanese equivalent downloaded |
| D13 | Japan factors: Ken French Japan factors converted from USD to yen | agreed simplest option |
| D14 | Japan turnover starts 1996 | Bloomberg TURNOVER history; 1995 values imputed |
| D15 | Compustat linked to CRSP by 8-digit CUSIP (header CUSIP, then historical ncusip; ambiguous CUSIPs dropped) instead of the CCM link table | our WRDS account has no CCM licence; match rate is logged by 05_build_us.py. The code switches back to CCM automatically if the link table is ever downloaded |
| D16 | CRSP delisting returns of exactly -100% are kept (335 daily, 338 monthly, 1965-2020) | a total loss is a real outcome; the feature builder floors at -99.99% only where it takes log returns |

## Results of the Japan build (5 Dec 2026)

- 3,001 stocks; universe 622,250 stock-months (1,233 to 2,189 a month).
- 16.5 million daily returns 1990-2025; 99.7% of universe months have market cap and return; 97.4% have traded value.
- Fundamentals available for 94.5% of universe months (69% in 1995, 98% from 2010).
- Toyota check: market cap March 2024 = 61.9 trillion yen; total assets FY2024 = 90.1 trillion yen.

## Results of the US build (5 Dec 2026)

- 24,720 CRSP common stocks; universe 3,174,732 stock-months 1965-2020 (2,231 to 7,466 a month from 1970; peak November 1997; NASDAQ enters December 1972).
- 67.0 million daily returns; 98.7% of universe months have both return and market cap; 90.4% have traded value.
- Compustat linked by CUSIP (D15): 27,918 of 41,708 Compustat firms; fundamentals available for 83.6% of universe months from 1975 (CCM typically gives about 90%).
- Spot checks: total US market cap December 2020 = $39.1 trillion; Apple = $2.23 trillion.
- The monthly table also holds 18,334 delisting months outside the universe (return, no market cap): features must join to the universe.
- No cleaning of CRSP returns (Paper uses CRSP as is): 234 daily returns above +300% are kept as genuine.

## Clean export (`data/clean`, both markets)

stocks.csv 27,721 rows; stock_months.csv 4,018,233; fundamentals.csv 355,641; market_daily.csv 22,932; market_monthly.csv 1,104; daily_returns.csv.gz 83.5 million (497 MB).
