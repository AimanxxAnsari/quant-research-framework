# quant-research-framework

[![CI](https://github.com/AimanxxAnsari/quant-research-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/AimanxxAnsari/quant-research-framework/actions/workflows/ci.yml)

**A cross-asset quant research framework built on a point-in-time, reproducible data foundation.**

An independent quant research project on rates, FX and commodity data, built only from public
sources (Federal Reserve, U.S. Treasury, BLS, OECD and others; see
[Data sources and terms](#data-sources-and-terms)): statistics, energy-futures term structure, a
backtesting engine with overfitting controls, synthetic-data validation, relative value,
systematic strategies, risk (VaR / ES / EVT / copulas), portfolio construction and yield-curve
models, volatility forecasting and regime models. Every number is traceable to raw data, code
and assumptions.

**Findings so far** (numbers in each section, regenerated from the data):
- Daily returns on bonds and currencies all have far fatter tails than a normal
  distribution, and the range-based volatility estimators are biased low when part of the
  variance arrives overnight ([Pillar 2](#pillar-2-results)).
- Sampling time matters: noon FX fixings miss part of the bond market's afternoon, so daily
  correlations understate the weekly link ([Pillar 2](#pillar-2-results)).
- Popular trading rules do not survive correction for the number of rules tried, and the best
  in-sample picks fall back out of sample, in a pre-registered study with a sealed holdout
  ([Pillar 4](#pillar-4-do-popular-trading-rules-survive-overfitting-correction)).
- Standard tests fool you often on small samples: spurious cointegration, biased half-lives and
  overfit backtests, measured on synthetic data with known answers ([Pillar 5](#pillar-5-results)).
- Futures mechanics hold up against known answers: a stitched front-month series reconciles
  exactly with the P&L of the contracts held, and a Kalman filter recovers a two-factor
  commodity model's parameters, except the drift, which needs far more data
  ([Pillar 3](#pillar-3-futures-lab)).
- Managed money does not detectably follow weekly inventory surprises in crude or natural gas,
  in a pre-registered test on CFTC and EIA data ([Pillar 3](#pillar-3-futures-lab)).
- Pairs and butterfly rules on Treasuries and currencies do not beat cash once the number of
  pairs and settings tried is allowed for, as stated in advance, and none beats cash in the
  holdout either
  ([Pillar 6](#pillar-6-pairs-and-statistical-arbitrage)).
- Currency carry earns a positive premium and uncovered interest parity is rejected; bond carry
  and currency momentum show nothing; a volatility-scaled trend portfolio is strongly positive
  but leans on Treasuries, runs at its leverage cap and earned most of its return before 2009.
  After the Holm adjustment across the five pre-registered tests, carry, the forward-premium
  result and trend survive; the forward holdout opens in 2029
  ([Pillar 7](#pillar-7-carry-the-forward-premium-puzzle-and-momentum)).
- GARCH(1,1) is hard to beat for currency volatility, but EGARCH forecasts Treasury volatility
  better; volatility targeting steadies volatility in every series yet lowers the Sharpe ratio
  on medium-term Treasuries, in a pre-registered test ([Pillar 11](#step-114-real-data-pre-registered)).
- Historical-simulation VaR fails its coverage test on all 18 portfolios and normal EWMA on all
  18, while GARCH-based methods pass on most; every significant loss comparison favours a
  GARCH-family or EWMA method over historical simulation, though not on most Treasury tenors, in
  a pre-registered backtest ([Pillar 9](#real-data-five-var-and-es-methods-on-16-series-and-two-books-step-95)).
- No portfolio method beats equal weights (1/N) on Treasuries and currencies after the Holm
  adjustment, and picking the best backtest is close to a coin flip; the sign of the gap flips
  with the estimation window, so the forward holdout is the real test
  ([Pillar 10](#step-106-which-allocation-method-survives-on-real-data)).
- Real-time volatility regimes do not significantly improve volatility targeting or a simple
  volatility-threshold rule on any series; the median gain is the small size the simulation
  predicted a per-series test cannot detect ([Pillar 13](#step-135-real-data-pre-registered)).

## Roadmap

| Pillar | Topic | Progress |
|---|---|---|
| 0 | Data foundation: collectors, immutable raw store, clean tables, quality checks | Built |
| 2 | Returns, volatility estimators, distributions, correlation and non-synchronous data, variance ratio, Hurst | Built, on public data (Treasury indices, FX) |
| 3 | Energy futures: contract mapping, roll engine, curves, convenience yield, Schwartz-Smith | Built: calendar, simulated market, roll engine, curve analytics, Kalman fit, CFTC/EIA data and a pre-registered positioning study (null result) ([design](docs/design/futures-lab.md)) |
| 4 | Backtesting engine, costs, walk-forward, purged CV, Deflated Sharpe, PBO | Built: two engines, validation toolkit, pre-registered study on public data (bonds, FX), engine lab app ([design](docs/design/backtester.md)) |
| 5 | Synthetic data and known-answer tests: how often methods fool you | Built |
| 6 | Pairs, cointegration, Kalman hedge ratios, PCA statistical arbitrage, copulas | Built and run: toolkit checked on simulated markets, pre-registered study on Treasury butterflies and FX pairs, development results and holdout A published (tag `pillar6-holdout-a-opened`); holdout B frozen, opens from 2027-12-01 ([design](docs/design/pairs.md), [pre-registration](docs/projects/pillar-6/PREREGISTRATION.md), [write-up](docs/projects/pillar-6/PROJECT.md)) |
| 7 | Trend, carry, cross-sectional momentum, FX forward-premium regression | Built and run: FX carry and the Fama regression, Treasury carry and roll-down, currency momentum and trend, all pre-registered; 3 of 5 tests survive Holm (FX carry, Fama slope, trend); frozen at tag `pillar7-full-history`, forward holdout from 2027-01-01 opens not before 2029-01-01 ([design](docs/design/trend-carry.md), [pre-registration](docs/projects/pillar-7/PREREGISTRATION.md), [write-up](docs/projects/pillar-7/PROJECT.md)) |
| 9 | Risk engine: VaR / ES, backtests, stress tests, EVT, copulas | Real-data study done (pre-registered, run once); no holdout ([design](docs/design/risk.md), [pre-registration](docs/projects/pillar-9/PREREGISTRATION.md), [write-up](docs/projects/pillar-9/PROJECT.md)) |
| 10 | Portfolio construction, factor models, yield-curve PCA, Nelson-Siegel-Svensson, short-rate models | Full-history study done (tag `pillar10-full-history`); forward holdout from 2027-01-01, opens from 2029-01-01 ([design](docs/design/portfolio.md), [pre-registration](docs/projects/pillar-10/PREREGISTRATION.md), [write-up](docs/projects/pillar-10/PROJECT.md)) |
| 11 | Volatility clustering, GARCH family, HAR on daily data, forecast evaluation, volatility targeting (in place of the variance risk premium, ADR-0060) | Built: nine models, robust-loss evaluation checked by simulation, pre-registered real-data study on 9 currencies and 7 Treasury indices ([design](docs/design/volatility.md), [pre-registration](docs/projects/pillar-11/PREREGISTRATION.md), [write-up](docs/projects/pillar-11/PROJECT.md)) |
| 12 | Forecast ledger and calibration | Logging live: weekly volatility forecasts in a hash-chained public ledger since 2026-12; one scored read from 2029-01-31 ([design](docs/design/forecast-ledger.md), [pre-registration](docs/projects/pillar-12/PREREGISTRATION.md)) |
| 13 | Regime models: HMM, Markov switching, change points | Full-history study done; forward holdout from 2027-12-01, opens from 2029-12-01 ([design](docs/design/regimes.md), [pre-registration](docs/projects/pillar-13/PREREGISTRATION.md), [write-up](docs/projects/pillar-13/PROJECT.md)) |

## Pillar 0: data foundation

```
collectors (FRED, Treasury)
        |  HTTP with retries; secrets in .env, redacted from every log and manifest
        v
data/raw/   immutable snapshots: <source>/<dataset>/<time>_<sha12>.<ext> + manifest.jsonl
        |  latest snapshot per dataset, parsed by pure functions
        v
data/clean/ observations.parquet | prices.parquet | series.parquet  + warehouse.duckdb (views)
        |
        v
quality checks: coverage, uniqueness, missing values, plausible ranges, OHLC consistency,
                jumps, freshness  ->  data/health.md, non-zero exit on any FAIL
```

| Source | Content | Coverage at first build |
|---|---|---|
| FRED | 30 series: Treasury constant-maturity yields, fed funds, real yield, breakeven, 9 H.10 FX rates, CPI, unemployment, and short rates for 10 currencies (daily for USD and GBP, and EUR from October 2019; monthly OECD averages otherwise) | from 1947 (series-dependent) to the latest release |
| US Treasury | Daily par nominal (from 1990) and real (from 2003) yield curves, 19 tenors | 1990 to latest |
| CFTC | Commitments of Traders, disaggregated: open interest and positions of producers, swap dealers, managed money and others, for WTI crude and natural gas (NYMEX) | 2006 to latest, weekly |
| EIA | Weekly US crude oil stocks (excl. SPR) and Lower 48 working gas in storage, from EIA surveys | 1982 / 2010 to latest |
| Built from the above | Treasury 2, 5, 10 and 30-year par-bond total-return indices (ADR-0017) | from 1962 (series-dependent) |

### Public price series

<!-- PUBLIC_PRICES:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

Data through 2026-12-09. Regenerate with `uv run qrf study prices`; the numbers change
as new data arrive, and reproduce with your own free FRED key.

Each Treasury index buys a par bond at yesterday's constant-maturity yield and reprices it
exactly at today's yield, $R_t = c\,\Delta t + P(y_t; c, M - \Delta t) - 1$ with $c = y_{t-1}$,
so a day with no yield change earns only the carry. These are indices, not traded instruments:
no bid-ask spread and no roll-down.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/prices/figures/public_prices-dark.png"><img src="reports/prices/figures/public_prices.png" alt="Treasury total-return indices" width="100%"></picture>

| ticker | series | from | days | annual return | annual volatility | worst day |
|---|---|---|---|---|---|---|
| UST2Y_TR | UST 2Y par-bond total return | 1976-06-01 | 12627 | 5.2% | 2.3% | -1.3% |
| UST3Y_TR | UST 3Y par-bond total return | 1962-01-02 | 16219 | 5.3% | 3.1% | -2.1% |
| UST5Y_TR | UST 5Y par-bond total return | 1962-01-02 | 16219 | 5.5% | 4.6% | -2.3% |
| UST7Y_TR | UST 7Y par-bond total return | 1969-07-01 | 14349 | 6.1% | 6.2% | -3.0% |
| UST10Y_TR | UST 10Y par-bond total return | 1962-01-02 | 16219 | 5.8% | 7.3% | -3.5% |
| UST20Y_TR | UST 20Y par-bond total return | 1993-10-01 | 8301 | 4.5% | 11.7% | -6.1% |
| UST30Y_TR | UST 30Y par-bond total return | 1977-02-15 | 12449 | 6.8% | 13.6% | -7.2% |

- The 10-year index returned 5.8% a year since 1962 with
  7.3% volatility. Since 1993, when every index has data, volatility rises with maturity; return does not rise at every step.

<!-- PUBLIC_PRICES:END -->

Design: [`docs/design/data-foundation.md`](docs/design/data-foundation.md).
Decisions: [`docs/decisions/`](docs/decisions/).

**Data is never committed.** Raw downloaded data and derived tables stay local
([ADR-0002](docs/decisions/ADR-0002-data-licensing.md)); the repository holds code, configuration,
tests on synthetic payloads, and documentation.

## Pillar 2: statistics toolkit

Modules in `quant_research.stats`: `returns` (simple/log, CAGR, drawdowns), `volatility`
(close-to-close, EWMA, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang), `distribution`
(moments, Jarque-Bera, tail frequency), `dependence` (beta, rolling correlation, lead-lag,
non-synchronous correction), `random_walk` (Lo-MacKinlay variance ratio with robust z*, R/S Hurst
with shuffled baseline, Lo's modified R/S). Every function has a known-answer test on simulated
data. Cross-asset monitor: `uv run qrf monitor`.

## Pillar 2 results

<!-- PILLAR2:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

Data through 2026-12-03. Regenerate with `uv run qrf study pillar2`; the numbers change as new
data arrive, and reproduce with your own free FRED key. Assets: the Treasury par-bond
total-return indices and six H.10 exchange rates (all public, ADR-0017, ADR-0020).

### Fat tails everywhere

| series | years | ann. vol | skew | excess kurtosis | 4-sd days per 100k | normal: per 100k |
|---|---|---|---|---|---|---|
| UST 2Y | 50.1 | 2.3% | 0.82 | 15.2 | 848 | 6.3 |
| UST 5Y | 64.3 | 4.6% | 0.32 | 7.4 | 598 | 6.3 |
| UST 10Y | 64.3 | 7.3% | 0.18 | 5.1 | 487 | 6.3 |
| UST 30Y | 49.4 | 13.6% | 0.06 | 4.3 | 289 | 6.3 |
| EUR | 27.8 | 9.1% | 0.11 | 2.5 | 229 | 6.3 |
| JPY | 55.6 | 10.1% | 0.66 | 9.1 | 550 | 6.3 |
| GBP | 55.6 | 9.4% | -0.35 | 6.9 | 471 | 6.3 |
| AUD | 55.6 | 10.9% | -2.50 | 72.2 | 485 | 6.3 |
| CAD | 55.6 | 6.5% | 0.08 | 9.3 | 514 | 6.3 |
| CHF | 55.6 | 11.0% | 0.41 | 14.5 | 414 | 6.3 |
| UST 10Y yield change | 64.3 | 1.0% | -0.25 | 9.1 | 660 | 6.3 |

Every series has 36 to 134 times as many 4-standard-deviation days as a
normal distribution would produce. Negatively skewed: GBP, AUD, UST 10Y yield change; positively
skewed: UST 2Y, UST 5Y, UST 10Y, EUR, JPY, CHF.

### Volatility estimators on bars with a known volatility

| estimator (21-day, true vol 20%) | mean ann. vol | bias vs true | RMSE of log ratio |
|---|---|---|---|
| close_to_close | 19.6% | -1.9% | 0.166 |
| ewma | 19.8% | -1.2% | 0.120 |
| parkinson | 16.0% | -20.1% | 0.238 |
| garman_klass | 15.5% | -22.3% | 0.261 |
| rogers_satchell | 15.6% | -22.0% | 0.261 |
| yang_zhang | 18.6% | -7.1% | 0.099 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar2/figures/vol_estimators_synthetic-dark.png"><img src="reports/pillar2/figures/vol_estimators_synthetic.png" alt="vol estimators" width="100%"></picture>

Public data give one price a day, so the range-based estimators are compared on simulated bars
whose true volatility is 20%, with 25% of the variance arriving
overnight. Parkinson, Garman-Klass and Rogers-Satchell see only the trading session, so they
read -22.3% to -20.1% low (missing the overnight share alone would give
-13.4%; sampling the range every five minutes also understates it). Yang-Zhang adds the
gap back (-7.1%) and has an error of 0.099 against
0.166 for close-to-close. Smallest error: **yang_zhang**.

### Non-synchronous data: noon FX fixings vs a 3:30 pm Treasury close

| UST 10Y (about 3:30 pm) vs | daily corr | corr(UST 10Y_t, X_t+1) | corr(UST 10Y_t, X_t-1) | lag-corrected daily | weekly corr | days |
|---|---|---|---|---|---|---|
| UST 30Y | 0.903 | 0.010 | -0.010 | 0.903 | 0.907 | 6923 |
| EUR | 0.088 | 0.055 | -0.003 | 0.140 | 0.129 | 6923 |
| JPY | 0.317 | 0.120 | -0.030 | 0.408 | 0.403 | 6923 |
| GBP | 0.027 | 0.033 | 0.019 | 0.079 | 0.032 | 6923 |
| AUD | -0.040 | -0.018 | 0.031 | -0.027 | -0.023 | 6923 |
| CAD | -0.082 | -0.049 | 0.027 | -0.104 | -0.099 | 6923 |
| CHF | 0.190 | 0.076 | -0.008 | 0.258 | 0.207 | 6923 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar2/figures/bond_fx_lead_lag-dark.png"><img src="reports/pillar2/figures/bond_fx_lead_lag.png" alt="lead-lag" width="100%"></picture>

FRED's H.10 exchange rates are fixed at noon New York; Treasury constant-maturity yields come
from prices at about 3:30 pm. A bond move
after noon can only reach the next day's FX fixing. The UST 30Y index, read at the same time
as the UST 10Y, is the control (next-day 0.01).

- **UST 30Y:** daily 0.90, next-day 0.01 (no detectable next-day effect); lag-corrected 0.90 vs weekly 0.91.
- **EUR:** daily 0.09, next-day 0.05 (significant positive next-day spillover); lag-corrected 0.14 vs weekly 0.13.
- **JPY:** daily 0.32, next-day 0.12 (significant positive next-day spillover); lag-corrected 0.41 vs weekly 0.40.
- **GBP:** daily 0.03, next-day 0.03 (no detectable next-day effect); lag-corrected 0.08 vs weekly 0.03.
- **AUD:** daily -0.04, next-day -0.02 (no detectable next-day effect); lag-corrected -0.03 vs weekly -0.02.
- **CAD:** daily -0.08, next-day -0.05 (significant negative next-day correlation); lag-corrected -0.10 vs weekly -0.10.
- **CHF:** daily 0.19, next-day 0.08 (significant positive next-day spillover); lag-corrected 0.26 vs weekly 0.21.

For 3 of the 4 pairs with a significant next-day effect (EUR, JPY, CAD), adding the lagged covariances brings the daily correlation closer to the weekly one. Significance: |corr| above 3/sqrt(days), about three standard errors.

### Random-walk tests: variance ratios (Lo & MacKinlay 1988)

| weekly log returns | VR(2) | VR(4) | VR(8) | VR(16) |
|---|---|---|---|---|
| UST 2Y | 1.13 | 1.39 (sig.) | 1.77 (sig.) | 2.11 (sig.) |
| UST 5Y | 1.07 | 1.21 (sig.) | 1.37 (sig.) | 1.42 (sig.) |
| UST 10Y | 1.04 | 1.12 | 1.22 | 1.21 |
| UST 30Y | 0.99 | 1.04 | 1.11 | 1.11 |
| EUR | 1.00 | 1.01 | 1.04 | 1.06 |
| JPY | 1.04 | 1.13 (sig.) | 1.22 (sig.) | 1.33 (sig.) |
| GBP | 1.01 | 1.01 | 1.07 | 1.15 |
| AUD | 0.98 | 0.96 | 1.00 | 1.03 |
| CAD | 1.00 | 0.96 | 0.93 | 0.92 |
| CHF | 1.03 | 1.05 | 1.07 | 1.10 |

VR(q) above 1 indicates trending, below 1 mean reversion. "(sig.)" marks ratios significant at 5%
using the heteroskedasticity-robust z* **after Holm correction across all 40 tests**.
Significant after correction: JPY, UST 2Y, UST 5Y (9 of 40
tests). For the bond indices (UST 2Y, UST 5Y) part of this is mechanical: each week's return includes the carry, which follows the slowly moving yield, so the average return drifts over the decades and longer horizons look more persistent. It is not evidence of a tradable trend.

### Long memory? Hurst exponent vs Lo's modified R/S

| daily log returns | R/S Hurst | shuffled baseline | baseline sd | Lo V | Lo rejects no long memory |
|---|---|---|---|---|---|
| UST 10Y | 0.557 | 0.541 | 0.014 | 2.128 | yes |
| UST 30Y | 0.549 | 0.537 | 0.020 | 1.715 | no |
| EUR | 0.566 | 0.535 | 0.019 | 1.415 | no |
| JPY | 0.587 | 0.530 | 0.018 | 1.520 | no |
| AUD | 0.541 | 0.533 | 0.017 | 1.132 | no |

The classical R/S Hurst exponent is above 0.5 even on shuffled data (small-sample bias), so it is
read against that baseline. Lo's modified R/S statistic, robust to short-range dependence, rejects
"no long memory" (outside [0.809, 1.862]) for: UST 10Y
(1 of 5 tests at 5%, uncorrected). With 5 tests, the chance of at
least one false rejection is 23%.

### Cross-asset correlation

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar2/figures/correlation_matrix-dark.png"><img src="reports/pillar2/figures/correlation_matrix.png" alt="correlation" width="100%"></picture>

Weekly correlations, full sample against the last 12 months: EUR and CHF 0.77 and
0.86; the 10-year bond and AUD -0.02 and 0.21. Correlations move
over time, which is why later pillars estimate them on rolling windows and stress them.

<!-- PILLAR2:END -->

## Pillar 5: synthetic data and known-answer tests

Generators with known parameters in `quant_research.validation.synthetic` (GBM, Ornstein-Uhlenbeck,
GARCH(1,1) with Student-t innovations, cointegrated pairs, independent random walks, Markov
regime switching), estimators in `stats.mean_reversion` (AR(1) half-life, Engle-Granger), VaR
forecasts and the Kupiec test in `risk.var`, and overfitting tools in `validation.overfitting`
(expected maximum Sharpe, look-ahead-free moving-average crossover).

## Pillar 5 results

<!-- PILLAR5:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar5`. Every row below
uses data where the right answer is known.

### How often do standard methods fool you?

| test or estimator | truth / nominal | measured |
|---|---|---|
| Engle-Granger test, unrelated random walks | 5.0% | 3.2% |
| Naive levels t-test, unrelated random walks | 5.0% | 89.8% |
| Variance ratio z (homoskedastic), GARCH data | 5.0% | 24.8% |
| Variance ratio z* (robust), GARCH data | 5.0% | 5.6% |
| 99% VaR, EWMA + normal, fat-tailed data | 1.0% | 1.9% |
| Half-life estimate, 250 days, true 10 | 10.0 | 8.2 (median) |
| Best of 100 no-skill strategies, 10y Sharpe | 0.00 | 0.78 |

### Mean reversion: half-lives are underestimated in short samples

| sample (true half-life 10) | median estimate | 5th pct | 95th pct | share below truth |
|---|---|---|---|---|
| 125 days | 7.2 | 3.4 | 15.7 | 77% |
| 250 days | 8.2 | 4.5 | 14.0 | 73% |
| 500 days | 9.1 | 6.0 | 13.9 | 65% |
| 1000 days | 9.5 | 7.4 | 12.7 | 61% |
| 2500 days | 9.9 | 8.2 | 11.9 | 53% |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar5/figures/half_life_bias-dark.png"><img src="reports/pillar5/figures/half_life_bias.png" alt="half-life" width="100%"></picture>

OLS on an AR(1) is biased towards faster mean reversion (Kendall 1954). With one year of data
the median estimate is 8.2 days for a true 10, and the
90% range spans 4.5 to 14.0 days.

### Cointegration: spurious relationships and screening

- Regressing one unrelated random walk on another: the naive t-test calls the slope significant
  in **89.8%** of cases (should be 5%), with median R-squared
  0.19 (Granger & Newbold 1974).
- The Engle-Granger residual test does not over-reject: **3.2%** false
  positives at a 5% level.
- Power on a true pair (500 days, hedge ratio 1.5): **98.2%** with a 10-day
  half-life, **12.5%** with a 50-day half-life.
- Screening 190 candidate pairs built from 20 unrelated random walks finds
  **10.4** "cointegrated" pairs on average, all false. Any pairs screen
  must report how many pairs were tested (5.5% of
  pairs pass at a 5% level, as expected when no relationship exists).

### Volatility clustering breaks naive test statistics

| rejection rate at 5%, VR(2) | homoskedastic z | robust z* |
|---|---|---|
| iid normal | 3.0% | 3.2% |
| GARCH(1,1) | 24.8% | 5.6% |

On returns with GARCH volatility clustering the homoskedastic variance-ratio statistic rejects
a true random walk far too often; the robust z* (used in Pillar 2) stays close to 5%.

### 99% Value at Risk on fat-tailed, clustered returns

| 99% VaR method on GARCH-t data | mean breach rate (target 1%) | Kupiec rejects at 5% |
|---|---|---|
| true conditional vol (t quantile) | 1.0% | 2.0% |
| EWMA + normal quantile | 1.9% | 100.0% |
| historical 250-day | 1.5% | 72.0% |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar5/figures/var_breach_rates-dark.png"><img src="reports/pillar5/figures/var_breach_rates.png" alt="var" width="100%"></picture>

Knowing the true volatility and tail shape gives the right breach rate. A normal quantile on
Student-t returns under-reserves, and a slow historical window reacts late to volatility
clusters. Pillar 9 extends this with conditional-coverage tests and Expected Shortfall.

### Backtest overfitting: the best of many no-skill strategies

| no-skill strategies, 10 years each | best in-sample Sharpe (simulated) | theory E[max] |
|---|---|---|
| 1 strategy | -0.01 | 0.00 |
| 10 strategies | 0.49 | 0.50 |
| 100 strategies | 0.78 | 0.80 |
| 1000 strategies | 1.02 | 1.03 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar5/figures/max_sharpe_vs_trials-dark.png"><img src="reports/pillar5/figures/max_sharpe_vs_trials.png" alt="max sharpe" width="100%"></picture>

Trying more strategies on noise mechanically raises the best Sharpe ratio, closely matching the
Bailey & Lopez de Prado formula. A grid of 25 moving-average crossover rules
on a driftless random walk produced a best in-sample Sharpe of **0.41** and an
out-of-sample Sharpe of **-0.07** for the selected rule. Because the rules are highly
correlated, the in-sample maximum is below the independent-trials benchmark
(0.63); the effective number of trials is smaller than the grid size.
Pillar 4 uses this benchmark in the Deflated Sharpe Ratio.

<!-- PILLAR5:END -->

## Pillar 3: futures lab

Contract calendars from the published CL and NG rules, and a simulated two-factor
(Schwartz-Smith) market with seasonality and a storage link, so every futures mechanic is tested
against a known answer ([design](docs/design/futures-lab.md),
[project page](docs/projects/pillar-3/PROJECT.md)). No public futures prices exist on terms this
project can use (ADR-0020), so the real-data part uses public positioning (CFTC) and
inventories (EIA surveys).

<!-- FUTURES:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

Simulated, with fixed seeds, so these numbers reproduce exactly: regenerate with
`uv run qrf study futures`. No real futures prices are used (ADR-0020, ADR-0021).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/futures/figures/curves-dark.png"><img src="reports/futures/figures/curves.png" alt="simulated futures curves" width="100%"></picture>

- The crude-like market (2010 to 2024, Schwartz and
  Smith's crude oil parameters) is backwardated on 54% of days. In this model the
  12-month curve slope is set almost entirely by the short-term factor (correlation
  -1.00): a high short-term factor, a tight market, means backwardation.
- Simulated inventories are low when the market is tight: correlation -0.94 between the
  short-term factor and log inventory, by construction (the storage link the lab will test).

### Rolling and back-adjustment

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/futures/figures/roll-dark.png"><img src="reports/futures/figures/roll.png" alt="continuous futures series" width="100%"></picture>

- Holding the front month and rolling 5 business days before expiry takes
  180 rolls. One contract held throughout earns +151.76 per unit; the unadjusted
  price moves +70.26. The difference, -81.50, is the sum of the price gaps at
  the rolls, so the unadjusted price understates what a holder earned by 81.50. The Panama series falls to -33.91, below zero, so its percentage changes mean nothing; returns come from the ratio series or the return index.
- Reconciliation (the Pillar 3 check): the Panama series changes by the summed contract P&L
  exactly, and the ratio-adjusted series matches the return index to within
  3.7e-14.

### Carry, convenience yield and the theory of storage

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/futures/figures/carry-dark.png"><img src="reports/futures/figures/carry.png" alt="convenience yield and seasonal roll yield" width="100%"></picture>

- Cost of carry, $F_2 = F_1 e^{(r - y)(\tau_2 - \tau_1)}$, gives the implied convenience yield
  $y$ (net of storage, with a flat 3% rate). On the crude-like market, regressing log
  inventory on it gives a slope of -0.860 ($R^2$ 0.89): low stocks, high
  convenience yield, as the theory of storage says.
- Inverting the model on one spread recovers the short-term factor to within 1.8e-14, and
  the storage link comes back as -1.005 (standard error 0.006) against the
  -1.0 built into the simulation.
- On the gas-like market the median front roll yield runs from -109.7% (month
  8) to +62.2% (month 2) a year, and the calendar month alone explains
  54% of its variance.

### Estimating the model back: Kalman filter and maximum likelihood

| parameter | true | estimate | standard error | z |
|---|---|---|---|---|
| kappa | 1.4900 | 1.4846 | 0.0188 | -0.2860 |
| sigma_chi | 0.2860 | 0.2912 | 0.0083 | 0.6222 |
| lambda_chi | 0.1570 | 0.0856 | 0.0753 | -0.9472 |
| mu_xi | -0.0125 | 0.0542 | 0.0373 | 1.7880 |
| sigma_xi | 0.1450 | 0.1445 | 0.0042 | -0.1212 |
| mu_xi_star | 0.0115 | 0.0110 | 0.0017 | -0.3122 |
| rho | 0.3000 | 0.3651 | 0.0381 | 1.7080 |
| sigma_e | 0.0050 | 0.0050 | 0.0001 | -0.5363 |

The filter sees only weekly log prices of contracts 1, 3, 6, 9 and 12 with measurement error
(0.005 in logs) and starts from a deliberately poor guess. 8 of 8
parameters land within two standard errors of the truth. The least precise, relative to their
size, are lambda_chi and mu_xi: drifts and risk premia need far longer samples than
volatilities and mean reversion, as Schwartz and Smith found on real crude oil.

<!-- FUTURES:END -->

### Real data: does managed money follow inventory surprises?

<!-- POSITIONING:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

Pre-registered ([plan](docs/projects/pillar-3/PREREGISTRATION.md), tag
`pillar3-preregistration`) and run once as written. Data through 2026-12-01 (CFTC and EIA,
public domain); regenerate with `uv run qrf study positioning`, and the numbers move as new weeks
arrive. Crude from 2006-06-13, gas from 2015-01-06.

$$\Delta net_{k+h} = a + b\,s_k + c\,\Delta net_k + e,$$

with $net$ managed money's net position in points of open interest and $s_k$ the inventory
surprise (stock change minus the five-year average for that week) published after position date
$k$. "Effect of 1 sd" is $b$ times one standard deviation of the surprise (4.75
million barrels for crude, 44.5 Bcf for gas).

| market | horizon | effect of 1 sd | stderr of effect | t | p | p (Holm) | R2 | weeks |
|---|---|---|---|---|---|---|---|---|
| crude | 1 | -0.085 | 0.044 | -1.94 | 0.0528 | 0.3166 | 0.022 | 1053 |
| crude | 2 | +0.097 | 0.044 | +2.23 | 0.0256 | 0.2048 | 0.006 | 1052 |
| crude | 3 | -0.005 | 0.043 | -0.12 | 0.9055 | 1.0000 | 0.005 | 1051 |
| crude | 4 | -0.031 | 0.042 | -0.73 | 0.4674 | 1.0000 | 0.007 | 1050 |
| gas | 1 | +0.058 | 0.075 | +0.78 | 0.4361 | 1.0000 | 0.066 | 615 |
| gas | 2 | +0.193 | 0.089 | +2.16 | 0.0305 | 0.2132 | 0.010 | 614 |
| gas | 3 | +0.123 | 0.097 | +1.27 | 0.2051 | 1.0000 | 0.011 | 613 |
| gas | 4 | +0.055 | 0.071 | +0.76 | 0.4448 | 1.0000 | 0.008 | 612 |

None of the 8 tests is significant after Holm correction: no detectable effect of inventory surprises on managed money in the following weeks. One week after the report the effect of a one-sd surprise is
-0.085 points of open interest for crude and +0.058 for gas. The
regressions explain at most 6.6% of the weekly changes ($R^2$, including the lagged
change).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/positioning/figures/effects-dark.png"><img src="reports/positioning/figures/effects.png" alt="effects by horizon" width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/positioning/figures/levels-dark.png"><img src="reports/positioning/figures/levels.png" alt="positioning and stocks in levels" width="100%"></picture>

Limits: no prices are used (ADR-0020), so an effect could run through the price move an
inventory surprise causes; positions are weekly snapshots; holiday delays are not modelled.

<!-- POSITIONING:END -->

## Pillar 4: do popular trading rules survive overfitting correction?

507 trials, pre-registered and then moved to public data as recorded deviations: the eight
close-only rule families (39 trials per asset) on four Treasury par-bond total-return indices
(long/flat against buy-and-hold) and nine currencies (long/short against cash), with
realistic timing and costs, then corrected for the search with SPA, StepM, BHY haircuts, the
Deflated Sharpe Ratio, PBO, walk-forward and CPCV. The first run used vendor ETF prices and was
withdrawn (ADR-0015); the plan and every deviation are in the
[pre-registration](docs/projects/pillar-4/PREREGISTRATION.md).

### Development results

<!-- PILLAR4:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

Development period only (each asset from its start to 2023-11-30); the holdout is
still sealed. Data through 2026-12-03; generated by commit
`13c4aab` with `uv run qrf study pillar4`. Results use live public data
(FRED), so they reproduce with your own free FRED key and shift slightly as data are revised.
Assets: four Treasury par-bond indices (long/flat vs buy-and-hold) and nine currencies
(long/short vs cash), 39 close-only trials each, 507 in all (Brent removed, ADR-0020). Plan and
deviations: [pre-registration](docs/projects/pillar-4/PREREGISTRATION.md). Every trial:
[`trials.csv`](reports/pillar4/development/trials.csv).

| Test | Question | Result | Outcome |
|---|---|---|---|
| H1 | Does any trial beat its benchmark, allowing for the search? (SPA p-value) | bonds 0.75, FX 0.20, all 0.21 | 'no trial beats its benchmark' not rejected |
| H2 | Which trials survive? (StepM; BHY haircut) | StepM 0; BHY 0 of 507 | none survive |
| H3 | Is the best trial more than luck? (Deflated Sharpe) | bonds 0.73, FX 0.89 | below 0.95 for both |
| H4 | Does the in-sample best stay above the median out of sample? (median PBO) | bonds 0.38, FX 0.41 | PBO above 0.5 for 5 of 13 assets |
| H5 | Does re-picking the best rule so far beat the benchmark out of sample? | positive for 50% of bonds, 78% of FX | see per-asset chart |
| H6 | Share of trials beating the benchmark after costs (1x) | bonds 46%, FX 66% | see cost chart |


**What the numbers say.** The best bond trial, `UST2Y_TR|filter rule|x=0.1`, has an active
Sharpe ratio of 0.24, against a luck threshold of
0.17 for 4 effective
trials: DSR 0.73 (0.06 if all
156 trials count as independent). The best currency trial,
`JPY|time-series momentum|lookback=252`, reaches 0.53: DSR 0.89
(0.47 with all 351 trials).

**Where "winning" comes from.** Across the four bond indices, the share of rules beating
buy-and-hold has a correlation of 0.20 with the asset's own buy-and-hold return (four
points, so only a rough guide). None of the four lost money when held over its development period.

**Currencies.** This is a replication: their earlier results and holdout were already seen
(pre-registration, deviation 2026-12-07). 66% of currency trials beat cash, and the
families with a positive median are MA crossover, time-series momentum, price vs MA, channel breakout, filter rule, MACD. The SPA p-value for currencies is
0.20: within what the search alone produces.

**Costs.** The worst trial, `UST2Y_TR|MACD|fast=5,slow=35,signal_span=5`, has an active Sharpe of -0.44 with
costs and -0.00 without; most of that gap is costs: frequent trading at a fixed cost.


<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar4/development/figures/family_active_sharpe-dark.png"><img src="reports/pillar4/development/figures/family_active_sharpe.png" alt="active Sharpe by rule family" width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar4/development/figures/buyhold_vs_rules-dark.png"><img src="reports/pillar4/development/figures/buyhold_vs_rules.png" alt="buy-and-hold return vs share of rules beating it" width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar4/development/figures/in_vs_out_of_sample-dark.png"><img src="reports/pillar4/development/figures/in_vs_out_of_sample.png" alt="best in-sample vs walk-forward out-of-sample" width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar4/development/figures/costs-dark.png"><img src="reports/pillar4/development/figures/costs.png" alt="share of trials beating the benchmark by cost level" width="100%"></picture>

The ten trials with the highest active Sharpe ratio (annualised; p-values two-sided):

| trial | class | Sharpe (1x) | Sharpe (3x) | p single | p BHY | haircut Sharpe |
|---|---|---|---|---|---|---|
| JPY\|time-series momentum\|lookback=252 | fx | 0.53 | 0.51 | 0.001 | 1.00 | 0.00 |
| NZD\|filter rule\|x=0.05 | fx | 0.44 | 0.43 | 0.002 | 1.00 | 0.00 |
| JPY\|MA crossover\|fast=10,slow=50 | fx | 0.44 | 0.41 | 0.008 | 1.00 | 0.00 |
| AUD\|filter rule\|x=0.02 | fx | 0.42 | 0.38 | 0.016 | 1.00 | 0.00 |
| SEK\|MA crossover\|fast=50,slow=200 | fx | 0.42 | 0.42 | 0.007 | 1.00 | 0.00 |
| SEK\|MA crossover\|fast=20,slow=200 | fx | 0.42 | 0.41 | 0.008 | 1.00 | 0.00 |
| JPY\|channel breakout\|n=200 | fx | 0.41 | 0.40 | 0.013 | 1.00 | 0.00 |
| SEK\|filter rule\|x=0.1 | fx | 0.40 | 0.40 | 0.010 | 1.00 | 0.00 |
| JPY\|MA crossover\|fast=10,slow=100 | fx | 0.39 | 0.37 | 0.018 | 1.00 | 0.00 |
| NZD\|MA crossover\|fast=50,slow=200 | fx | 0.38 | 0.37 | 0.008 | 1.00 | 0.00 |

Engine check: 25 randomly chosen trials re-run on the loop
engine; largest NAV gap 2.4e-14.

<!-- PILLAR4:END -->

### Holdout A

<!-- PILLAR4_HOLDOUT:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

Holdout 2023-12-01 to 2026-12-03, opened once and committed
unchanged (tag `pillar4-holdout-a-opened`). Generated by commit `13c4aab`;
data through 2026-12-03. Re-running every trial on the full history reproduced
the development returns exactly, so no holdout data reached the development results.
Each asset runs to the last date with both its price and its short rates: AUD, CAD, CHF, JPY, NOK, NZD, SEK to 2026-10-01; EUR, GBP to 2026-11-23; UST10Y_TR, UST2Y_TR, UST30Y_TR, UST5Y_TR to 2026-12-03.
Rebuilt without Brent from the saved full-history returns, re-running nothing on new data (pre-registration deviation 2026-12-07 b); no frozen selection changed.

**Trials taken forward:** no H2 survivors, so the 10 best development trials. 3 of 10 have a positive active Sharpe
ratio in the holdout; their average goes from 0.42 in development to -0.48.
They are on 4 assets: AUD, JPY, NZD, SEK.

**Verdict (unseen assets only, deviation 2026-12-07 point 5):** none of the forwarded trials is on a bond index (the registered rule took the best development trials, all currencies), so the unseen test is: the walk-forward picks on the four bond indices are positive for 25% of them (median active Sharpe -0.32).
Currency rows are shown but were already seen when the original holdout was opened, so they are
not an independent test. Holdout B (for each asset, the data after its holdout A ends) is
frozen in
[`forward_frozen.json`](reports/pillar4/holdout/forward_frozen.json) and opens once, not before
2027-12-01.

**Walk-forward picks** (re-choosing the best rule so far each year): positive for
25% of bonds (median -0.32) and
44% of currencies (median -0.05).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar4/holdout/figures/holdout-dark.png"><img src="reports/pillar4/holdout/figures/holdout.png" alt="holdout results" width="100%"></picture>

| trial | status | development Sharpe | holdout Sharpe | holdout days |
|---|---|---|---|---|
| JPY\|time-series momentum\|lookback=252 | already seen, not independent | 0.53 | -0.08 | 710 |
| NZD\|filter rule\|x=0.05 | already seen, not independent | 0.44 | -1.65 | 710 |
| JPY\|MA crossover\|fast=10,slow=50 | already seen, not independent | 0.44 | 0.16 | 710 |
| AUD\|filter rule\|x=0.02 | already seen, not independent | 0.42 | 0.26 | 710 |
| SEK\|MA crossover\|fast=50,slow=200 | already seen, not independent | 0.42 | -0.69 | 710 |
| SEK\|MA crossover\|fast=20,slow=200 | already seen, not independent | 0.42 | -0.74 | 710 |
| JPY\|channel breakout\|n=200 | already seen, not independent | 0.41 | -0.41 | 710 |
| SEK\|filter rule\|x=0.1 | already seen, not independent | 0.40 | -0.45 | 710 |
| JPY\|MA crossover\|fast=10,slow=100 | already seen, not independent | 0.39 | 0.17 | 710 |
| NZD\|MA crossover\|fast=50,slow=200 | already seen, not independent | 0.38 | -1.34 | 710 |

Per-asset picks: [`walk_forward.csv`](reports/pillar4/holdout/walk_forward.csv).

<!-- PILLAR4_HOLDOUT:END -->

### Engine lab and study explorer

A local Streamlit app ([design](docs/design/app.md)). The **engine lab** runs any of the 14
rule families on one asset with the weights engine, the loop engine, or both. With both, each
engine's analysis sits side by side (metrics against the benchmark, growth of 1, drawdown,
position), followed by the comparison: metrics and their difference, the NAV gap over time, run
times and the look-ahead check. The **study explorer** shows the Pillar 4 results when they are
present (headline tests, trial Sharpe ratios, a filterable trial table, per-asset statistics,
the holdout); without results it says how to build them.

It works from a clean clone on a seeded synthetic market (no keys), or on your own data after
`make refresh`. Anything tuned in the lab is in-sample exploration, not part of the study.

```bash
uv sync --group app
uv run qrf app        # or: make app
```

## Pillar 6: pairs and statistical arbitrage

Pairs trading bets that two prices which have moved together will come back together. The
standard tools (the distance method, Engle-Granger and Johansen tests) are checked here on
simulated pairs first, where the right answer is known, before the pre-registered study on the
Treasury curve and currencies ([design](docs/design/pairs.md),
[ADR-0025](docs/decisions/ADR-0025-pillar6-on-public-data.md),
[ADR-0026](docs/decisions/ADR-0026-johansen-restricted-constant.md)).

For a pair of log prices $y_t, x_t$ the spread is $s_t = y_t - \alpha - \beta x_t$. The pair is
cointegrated when $s_t$ is stationary, $s_t = \phi s_{t-1} + \varepsilon_t$ with $|\phi| < 1$,
and the half-life of a deviation is $\ln(1/2) / \ln \phi$ days.

### Pair tests when the answer is known

<!-- PILLAR6:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar6`. Every number
below is computed by that command.

**False positives on unrelated random walks** (2,000 pairs per cell):

| test (nominal 5%) | 250 days | 1000 days |
|---|---|---|
| Engle-Granger, one ordering | 6.0% | 5.0% |
| Engle-Granger, better of two orderings | 9.2% | 8.5% |
| Johansen, constant restricted (ours) | 6.3% | 6.5% |
| Johansen, constant unrestricted (statsmodels default) | 11.9% | 12.0% |

- Keeping the better of the two Engle-Granger orderings is a second test in disguise:
  8.5% against 5.0% for one ordering at 1,000 days.
- statsmodels' Johansen default leaves the constant unrestricted, which assumes trending
  prices. On driftless walks it calls 12.0% of unrelated pairs cointegrated; restricting
  the constant to the cointegrating relation gives 6.5% (still a little above 5% in
  finite samples).

**Power on true pairs:**

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/pair_test_power-dark.png"><img src="reports/pillar6/figures/pair_test_power.png" alt="power by half-life" width="100%"></picture>

| half-life | Engle-Granger, 250 days | Engle-Granger, 1,000 days | Johansen, 250 days | Johansen, 1,000 days |
|---|---|---|---|---|
| 5 days | 97.0% | 100.0% | 75.0% | 100.0% |
| 10 days | 47.8% | 100.0% | 25.8% | 100.0% |
| 20 days | 16.8% | 98.2% | 10.5% | 81.5% |
| 40 days | 8.5% | 53.0% | 6.8% | 28.5% |
| 80 days | 7.5% | 16.8% | 6.8% | 8.2% |

**Selection:** 10 true pairs (hedge ratios 0.5 to 2, half-lives 5 to 40 days) hidden among
30 unrelated walks: 50 series, 1,225 candidate pairs, 30
repetitions per length. Average pairs picked:

| method (10 true pairs exist) | true pairs, 500 days | false pairs, 500 days | true pairs, 2,000 days | false pairs, 2,000 days |
|---|---|---|---|---|
| Distance: 10 smallest SSD | 4.0 | 6.0 | 4.6 | 5.4 |
| Engle-Granger: 10 smallest p-values | 2.5 | 7.5 | 8.8 | 1.2 |
| Engle-Granger: p < 5%, no correction | 5.2 | 72.0 | 10.0 | 78.0 |
| Engle-Granger: Holm at 5% | 0.4 | 0.1 | 6.0 | 0.1 |
| Engle-Granger: BHY at 5% | 0.2 | 0.0 | 6.0 | 0.1 |

- 500 days: the 10 closest pairs by distance hold 4.0 true pairs, the 10 smallest Engle-Granger p-values 2.5; the distance method does better.
- 2,000 days: the 10 closest pairs by distance hold 4.6 true pairs, the 10 smallest Engle-Granger p-values 8.8; Engle-Granger does better.
- Without a correction, Engle-Granger at 500 days passes 5.2 true and 72.0 false pairs. Holm cuts the false ones to 0.1 but keeps only 0.4 true pairs at 500 days, against 6.0 at 2,000 days: with 1,225 candidates the bar is p < 4e-05.

### Hedge ratios and half-lives when the answer is known

Median error (RMSE of the estimated hedge ratio against the truth, days 250 to 2,000),
4 settings, 30 simulated pairs each. Every estimate on day $t$ uses data up to day
$t-1$ only.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/hedge_tracking-dark.png"><img src="reports/pillar6/figures/hedge_tracking.png" alt="hedge tracking" width="100%"></picture>

| setting (true ratio starts at 1) | Kalman (MLE) | rolling OLS 60 | rolling OLS 250 |
|---|---|---|---|
| constant ratio, white-noise spread | 0.002 | 0.028 | 0.006 |
| constant ratio, spread half-life 10 | 0.015 | 0.187 | 0.070 |
| drifting ratio, white-noise spread | 0.009 | 0.039 | 0.025 |
| drifting ratio, spread half-life 10 | 0.030 | 0.190 | 0.077 |

- The Kalman filter has the lowest error in 4 of 4 settings. Its model assumes a white-noise spread; with a drifting ratio, an autocorrelated spread (half-life 10) multiplies its error by 3.4 and rolling OLS 250's by 3.0.

**Half-lives by window** (median of 500 simulated OU paths; corrected = Kendall bias
correction):

| window | true 10: raw | true 10: corrected | true 30: raw | true 30: corrected |
|---|---|---|---|---|
| 60 days | 5.3 | 11.2 | 7.8 | 31.3 |
| 120 days | 7.5 | 11.7 | 13.3 | 37.4 |
| 250 days | 8.6 | 10.8 | 19.2 | 34.5 |
| 1,000 days | 9.6 | 10.2 | 26.9 | 31.8 |

- True half-life 10 days: on 60-day windows the raw median is 5.3 and the corrected one 11.2; the corrected median is furthest off on 120-day windows (11.7).
- True half-life 30 days: on 60-day windows the raw median is 7.8 and the corrected one 31.3; the corrected median is furthest off on 120-day windows (37.4).

These are errors in the hedge ratio and the half-life, not trading results; the trading
comparison runs through the backtest engines in the pre-registered study.

### PCA residuals when the answer is known

**Stocks** (Avellaneda and Lee 2010): 5 principal components on 252 days, OU fit
on the last 60 days of each stock's cumulative residual. Simulated panels of
60 stocks, a quarter of them with random-walk residuals:

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/pca_filter-dark.png"><img src="reports/pillar6/figures/pca_filter.png" alt="PCA half-life filter" width="100%"></picture>

| filter | days scored, mean-reverting | days scored, random walk | median corr with true residual |
|---|---|---|---|
| half-life < 15, raw | 92.7% | 72.7% | 0.58 |
| half-life < 15, corrected | 59.7% | 33.1% | 0.50 |
| half-life < 30, raw | 98.1% | 87.0% | 0.57 |
| half-life < 30, corrected | 72.3% | 44.2% | 0.46 |

- With a 15-day half-life filter and raw estimates, random-walk stocks still get a score on
  72.7% of days (mean-reverting: 92.7%). The Kendall correction widens
  the gap from 20.1 to 26.7 percentage points, but scores the
  true mean-reverters less often (59.7%).

**Curve:** simulated Nelson-Siegel curve with OU noise per tenor, three PCA factors from yield
changes; the residual is what a butterfly trades. No real-curve statistic is computed until the
pre-registration is tagged.

| tenor (3 factors explain 98.5%) | true half-life | fitted half-life | corr with true noise |
|---|---|---|---|
| 2y | 5.00 | 13.05 | 0.30 |
| 3y | 10.00 | 12.53 | 0.87 |
| 5y | 5.00 | 8.85 | 0.69 |
| 7y | 10.00 | 11.38 | 0.76 |
| 10y | 5.00 | 4.77 | 0.80 |
| 20y | 10.00 | 9.66 | 0.85 |
| 30y | 5.00 | 8.44 | 0.61 |

- The residual's correlation with the true tenor noise ranges from 0.30
  (2y) to 0.87; fitted half-lives range from 4.8 to
  13.1 days against true values of 5 to 10.
  Removing the factors mixes each tenor's residual with its neighbours', most at the weakest
  tenor, so a single-tenor residual is a blend of nearby mispricings.

### Copulas when the answer is known

Five families (Gaussian, Student-t with $\nu = 4$, Clayton, Gumbel, Frank) fitted by maximum
pseudo-likelihood on ranks, best by AIC. Samples drawn from each family at a known Kendall tau.
Share of samples where AIC picks the true family:

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/copula_selection-dark.png"><img src="reports/pillar6/figures/copula_selection.png" alt="copula family selection" width="100%"></picture>

| true family | tau 0.3, 250 days | tau 0.3, 1,000 days | tau 0.5, 250 days | tau 0.5, 1,000 days |
|---|---|---|---|---|
| gaussian | 80% | 88% | 76% | 88% |
| student_t | 88% | 100% | 88% | 100% |
| clayton | 100% | 100% | 100% | 100% |
| gumbel | 100% | 100% | 96% | 100% |
| frank | 72% | 100% | 92% | 100% |

- Averaged over families and tau, AIC picks the true family 89% of the time with
  250 days and 98% with 1,000 days; the hardest family at 250
  days is gaussian. The median error in the fitted tau is 0.029
  and 0.012.
- These samples come from one clean family each; real returns need not follow any of the five,
  so AIC choosing a family on real data says which fits best, not which is true.

<!-- PILLAR6:END -->

<!-- PILLAR6-REAL:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

### Real data: development period

Pre-registered in [docs/projects/pillar-6/PREREGISTRATION.md](docs/projects/pillar-6/PREREGISTRATION.md)
(tag `pillar6-preregistration`) before any statistic below existed. Trading half-years from
1973-01-02 to 2019-12-31; public FRED data, so the numbers reproduce with your own
free key (`uv run qrf study pillar6-real`). Holdout A (2020 on) is opened separately, once.

- After allowing for the search, no family passes the SPA test: the data cannot tell the best trial apart from luck.
- StepM keeps 0 of 73 trials; the best trial's deflated Sharpe ratio reaches 0.95 in no family.
- Picking the best rule in sample does worse than a coin flip out of sample (PBO above 0.5) in: FX screen.
- 77% of trials have a positive Sharpe ratio before costs, 40% at the registered costs and 14% at three times those costs.
- The stop-loss raises the Sharpe ratio of 23 trials, lowers it for 30 and leaves 20 unchanged (the stop never fired). On the family averages, after Holm, it lowers it for Treasury butterflies (-0.20, p = 0.003).
- Before costs 96% of butterfly trials beat cash; at the registered costs 25% do. The par-bond indices are priced from the same fitted constant-maturity yields the signals use, so part of the gross butterfly profit may be curve-fitting noise that no one could trade.

**Tests per family** (H1 to H4; SPA p-values Holm-adjusted across the three families):

|  | trials | never traded | median Sharpe | best Sharpe | SPA p (Holm) | StepM survivors | BHY survivors | DSR of best | PBO |
|---|---|---|---|---|---|---|---|---|---|
| Treasury butterflies | 24 | 0 | -0.52 | 0.50 | 0.42 | 0 | 0 | 0.00 | 0.01 |
| FX short list | 42 | 0 | -0.03 | 0.35 | 1.00 | 0 | 0 | 0.42 | 0.45 |
| FX screen | 7 | 0 | -0.12 | 0.13 | 1.00 | 0 | 0 | 0.38 | 0.74 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/real_trials-dark.png"><img src="reports/pillar6/figures/real_trials.png" alt="Sharpe ratio of every trial and its stop-loss twin" width="100%"></picture>

**Stop-loss against no stop** (H6, Ledoit-Wolf test on each family's average, Holm-adjusted):

|  | Sharpe, no stop | Sharpe, stop | difference | p (Holm) | max drawdown, no stop | max drawdown, stop |
|---|---|---|---|---|---|---|
| Treasury butterflies | -1.67 | -1.87 | -0.20 | 0.003 | -7.2% | -7.3% |
| FX short list | 0.02 | 0.04 | 0.02 | 1.000 | -2.1% | -1.7% |
| FX screen | -0.06 | -0.06 | 0.01 | 1.000 | -1.5% | -1.4% |

**Share of trials with a positive Sharpe ratio at 0x to 3x the registered costs** (H5):

|  | cost x0 | cost x1 | cost x2 | cost x3 |
|---|---|---|---|---|
| Treasury butterflies | 96% | 25% | 8% | 4% |
| FX short list | 71% | 48% | 19% | 14% |
| FX screen | 43% | 43% | 43% | 43% |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/real_cumulative-dark.png"><img src="reports/pillar6/figures/real_cumulative.png" alt="Cumulative excess return of each family's average" width="100%"></picture>

Engine check: 14 trial series re-run on the loop engine; largest relative NAV gap
1.1e-14.

**First development run, kept for the record.** The first run (commit `e95a811`) built each
family's test matrix on the trading days of all three families instead of its own, against the
registered plan; the FX families got about five years of leading zero days and the
curve family a few FX-only days. It was found after
seeing the results and fixed without any other change (see Deviations in the pre-registration).
The affected tests from both runs:

|  | SPA p (Holm) | StepM survivors | PBO | stop-loss p (Holm) |
|---|---|---|---|---|
| Treasury butterflies, first run | 0.378 | 0 | 0.014 | 0.009 |
| Treasury butterflies, corrected | 0.417 | 0 | 0.014 | 0.003 |
| FX short list, first run | 1.000 | 0 | 0.515 | 1.000 |
| FX short list, corrected | 1.000 | 0 | 0.454 | 1.000 |
| FX screen, first run | 1.000 | 0 | 0.711 | 1.000 |
| FX screen, corrected | 1.000 | 0 | 0.739 | 1.000 |

### Real data: holdout A (opened once)

Holdout A runs from 2020-01-02 to 2026-12-09 (data through
2026-12-09). It was opened once, on 2026-12-25, from commit
`0357d42`, with the selections fixed by the development results. A first attempt the
same day stopped in the development re-check before any holdout statistic was computed: a few
Kalman trials differed from the committed development Sharpe ratios by more than the old
tolerance, most likely from a system maths library change. The tolerance was raised to
1e-06 in a dated Deviation (pre-registration, 2026-12-25) before this
run. In this run the largest development gap was 1.8e-08, and
4 trials were over 1e-9.

- The trial picked in each family (the best development trial, as no trial survived StepM or BHY) has a 95% interval that lies above zero in no family.
- Treasury butterflies, 2-10-30 distance: Sharpe ratio -0.10 (interval -0.85 to +0.65, includes zero).
- FX short list, AUD/CAD distance: Sharpe ratio +0.48 (interval -0.28 to +1.24, includes zero).
- FX screen, sscore static 1.25: Sharpe ratio -0.13 (interval -0.87 to +0.62, includes zero).
- Treasury butterflies, average of all trials: Sharpe ratio -4.42 (interval -5.18 to -3.66, below zero).
- FX short list, average of all trials: Sharpe ratio -0.26 (interval -1.01 to +0.49, includes zero).
- FX screen, average of all trials: Sharpe ratio -0.43 (interval -1.17 to +0.32, includes zero).
- After Holm across the three families, the stop-loss changes the family average's Sharpe ratio significantly in no family. Before the adjustment it would be significant for Treasury butterflies (-0.45, p = 0.028).

**Picked trials and family averages, without and with the stop-loss** (Lo 2002 intervals):

|  | Sharpe, no stop | 95% interval, no stop | Sharpe, stop-loss | 95% interval, stop-loss | days |
|---|---|---|---|---|---|
| Treasury butterflies: 2-10-30 distance | -0.10 | -0.85 to 0.65 | -0.21 | -0.95 to 0.54 | 1735 |
| Treasury butterflies: family average | -4.42 | -5.18 to -3.66 | -4.87 | -5.63 to -4.10 | 1735 |
| FX short list: AUD/CAD distance | 0.48 | -0.28 to 1.24 | 0.63 | -0.13 to 1.39 | 1688 |
| FX short list: family average | -0.26 | -1.01 to 0.49 | -0.24 | -0.99 to 0.50 | 1731 |
| FX screen: sscore static 1.25 | -0.13 | -0.87 to 0.62 | -0.13 | -0.87 to 0.62 | 1731 |
| FX screen: family average | -0.43 | -1.17 to 0.32 | -0.43 | -1.17 to 0.32 | 1731 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar6/figures/real_holdout-dark.png"><img src="reports/pillar6/figures/real_holdout.png" alt="Holdout A Sharpe ratios with 95% intervals" width="100%"></picture>

**Stop-loss against no stop on holdout A** (H6, Ledoit-Wolf test on each family's average):

|  | difference (stop minus no stop) | p | p (Holm) |
|---|---|---|---|
| Treasury butterflies | -0.45 | 0.028 | 0.084 |
| FX short list | +0.02 | 0.922 | 1.000 |
| FX screen | +0.00 | 1.000 | 1.000 |

Holdout B is frozen with the same selections: it uses data after 2026-12-09 and opens
on or after 2027-12-01.

<!-- PILLAR6-REAL:END -->

<!-- PILLAR7-SECTION:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

## Pillar 7: carry, the forward-premium puzzle and momentum

Pre-registered in [docs/projects/pillar-7/PREREGISTRATION.md](docs/projects/pillar-7/PREREGISTRATION.md) (tag `pillar7-preregistration`). Pillar 4 had already used these currencies and Treasury indices, so the full-history results below are not a fresh test; the clean test is the forward holdout from 2027-01-01, opened once, not before 2029-01-01. p-values in the tables below are unadjusted; the Holm-adjusted ones are in the summary.

### Summary and the Holm adjustment

Each test rejects when its Holm-adjusted p-value is below 0.05, adjusting across all five (pre-registration section 6). With $m = 5$ p-values sorted so that $p_{(1)} \le \dots \le p_{(5)}$, the adjusted value is

$$\tilde p_{(i)} = \min\Big(1,\ \max_{j \le i}\,(m - j + 1)\,p_{(j)}\Big).$$

Holm's step-down adjustment across the five headline tests leaves 3 of 5 significant at the 5% family-wise level: H1, H2 and H4b. H3 and H4a do not survive.

- H1, FX carry (HML_FX): 3.21% a year, unadjusted p 0.0122, Holm p 0.0367, so it rejects.
- H2, Fama slope equals 1: slope -0.22, unadjusted p 0.0015, Holm p 0.0060, so it rejects.
- H3, Treasury carry and roll-down: -0.04% a year, unadjusted p 0.5793, Holm p 0.6975, so it does not reject.
- H4a, Cross-sectional currency momentum: 1.06% a year, unadjusted p 0.3488, Holm p 0.6975, so it does not reject.
- H4b, Volatility-scaled trend, 16 series: 8.14% a year, unadjusted p below 0.0001, Holm p below 0.0001, so it rejects.

H1 survives with little margin: adjusted p above 0.01, a fifth of the threshold.

Rejecting a slope of 1 in H2 confirms the forward-premium puzzle: currencies with higher interest rates did not depreciate by the rate gap, as uncovered interest parity says they should. That is a statement about prices, not a trading result of its own; H1 tests whether trading on it paid.

| Test | Question | Estimate | t | p | Holm p | Rejects at 5% | Data through |
|---|---|---|---|---|---|---|---|
| H1 | FX carry (HML_FX) | 3.21% a year | 2.51 | 0.0122 | 0.0367 | yes | 2026-10-01 |
| H2 | Fama slope equals 1 | slope -0.22 | -3.17 | 0.0015 | 0.0060 | yes | 2026-10-01 |
| H3 | Treasury carry and roll-down | -0.04% a year | -0.55 | 0.5793 | 0.6975 | no | 2026-12-09 |
| H4a | Cross-sectional currency momentum | 1.06% a year | 0.94 | 0.3488 | 0.6975 | no | 2026-10-01 |
| H4b | Volatility-scaled trend, 16 series | 8.14% a year | 4.35 | below 0.0001 | below 0.0001 | yes | 2026-10-01 |

**Read with these disclosures.**

- **Prior use of the data.** Pillar 4 had already run its single-asset timing rules, including 12-month time-series momentum, on the nine currencies and four of the Treasury indices, and its currency trials earned carry on every position. So these full-history results are not a fresh test, and H4b is largely a replication of Pillar 4 on overlapping data.
- **Forward rates are approximated.** No public forward-rate data exists, so the forward premium is taken to be the interest differential (covered interest parity). CIP has not held exactly since 2008 (Du, Tepper and Verdelhan 2018), so H1, H2 and the currency legs of H4a and H4b, which earn carry at those rates, rest on an approximation.
- **The H4b leverage cap.** The registered rule targets 40% volatility per asset over $N$; the engine's gross limit of 4 scaled it down at 757 of 766 decisions (median uncapped gross 8.0). In practice H4b is a gross-4 portfolio with 73% of its gross weight in Treasury indices. Holding the same sizes always long (exploratory, not registered) earned 1.3% a year against 8.1% for the rule, so most of H4b's return came from timing rather than from owning the assets.
- **Before and after 2009.** Each headline estimate split at 2008-12-31, reported with no decision attached (pre-registration section 4):

| Test | Question | Full history | To 2008 | From 2009 |
|---|---|---|---|---|
| H1 | FX carry (HML_FX) | 3.21% a year | 3.15% a year | 3.28% a year |
| H2 | Fama slope equals 1 | slope -0.22 | slope -0.29 | slope -0.79 |
| H3 | Treasury carry and roll-down | -0.04% a year | 0.01% a year | -0.15% a year |
| H4a | Cross-sectional currency momentum | 1.06% a year | 2.96% a year | -1.37% a year |
| H4b | Volatility-scaled trend, 16 series | 8.14% a year | 10.72% a year | 1.42% a year |

**The forward holdout.** Every return from the first decision on or after 2027-01-01 is held back. It will be opened once, not before 2029-01-01, in a commit tagged `pillar7-holdout-opened`, and reported unchanged as a sign check on each headline test, whatever it shows.

### FX carry and the forward-premium puzzle

The carry portfolio is long the three currencies with the highest known interest differential against the dollar and short the three lowest, rebalanced at each month end. Its monthly excess return is

$$rx_{t+1} = \tfrac{1}{3}\sum_{i \in \text{top}} (\Delta q_{i,t+1} + d_{i,t}\tau_t) - \tfrac{1}{3}\sum_{i \in \text{bottom}} (\Delta q_{i,t+1} + d_{i,t}\tau_t)$$

where $q$ is the log dollar price of the currency, $d$ the rate differential and $\tau$ the month's year fraction.

**H1, FX carry.** HML_FX earned 3.2% a year over USD cash after costs, with volatility 7.5% and a Sharpe ratio of 0.43, over 493 months from 1985 to 2026 (data through 2026-10-01). The Newey-West t-statistic is 2.51; the unadjusted p-value, 0.0122, is below 0.05; the Holm-adjusted value is in the summary above. It earned 3.2% a year to 2008 and 3.3% after; the dollar factor earned -0.3% after 2008. The worst drawdown was -30.9%. Costs matter little at monthly rebalancing: at three times the assumed cost the return is 3.1% a year.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar7/figures/fx_carry_growth-dark.png"><img src="reports/pillar7/figures/fx_carry_growth.png" alt="Cumulative excess return of currency carry portfolios" width="100%"></picture>

|  | Return a year | Volatility | Sharpe | Worst drawdown | t (NW) | p |
|---|---|---|---|---|---|---|
| HML_FX (headline) | 3.2% | 7.5% | 0.43 | -30.9% | 2.51 | 0.0122 |
| Rank weights | 3.2% | 8.3% | 0.38 | -32.4% | 2.24 | 0.0250 |
| Dollar factor | 1.5% | 7.8% | 0.19 | -38.5% | 1.13 | 0.2569 |
| HML_FX to 2008 | 3.2% | 8.1% | 0.39 | -30.9% | 1.55 | 0.1212 |
| HML_FX from 2009 | 3.3% | 6.6% | 0.49 | -13.8% | 2.17 | 0.0297 |

The Fama regression is $\Delta q_{t+1} = a_i + b\,fp_t + e_{t+1}$ with $fp_t = (i_t - i^*_t)\tau_t$. Uncovered interest parity means $b = 1$.

**H2, the forward-premium puzzle.** The pooled slope is -0.22 (Driscoll-Kraay standard error 0.38, 4597 currency-months). Uncovered interest parity (slope 1) is rejected at 5% before adjustment (p = 0.0015). 5 of 9 currencies have a negative slope of their own, but each one alone is imprecise. The forward premium is the interest differential under covered interest parity, which has not held exactly since 2008.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar7/figures/fama_slopes-dark.png"><img src="reports/pillar7/figures/fama_slopes.png" alt="Fama regression slopes by currency with 95% intervals" width="100%"></picture>

|  | Slope | Std. error | t (slope = 1) | p (slope = 1) | Obs. |
|---|---|---|---|---|---|
| Pooled (headline) | -0.22 | 0.38 | -3.17 | 0.0015 | 4597 |
| Pooled to 2008 | -0.29 | 0.45 | -2.88 | 0.0040 | 2680 |
| Pooled from 2009 | -0.79 | 1.23 | -1.45 | 0.1466 | 1917 |
| EUR | -0.82 | 1.47 | -1.24 | 0.2153 | 332 |
| GBP | 0.58 | 1.98 | -0.21 | 0.8324 | 357 |
| AUD | -0.41 | 1.21 | -1.17 | 0.2427 | 433 |
| NZD | -0.72 | 0.46 | -3.72 | 0.0002 | 633 |
| JPY | -0.84 | 0.78 | -2.36 | 0.0184 | 494 |
| CHF | -0.24 | 0.51 | -2.45 | 0.0143 | 656 |
| CAD | 0.02 | 0.33 | -2.92 | 0.0035 | 620 |
| NOK | 0.33 | 0.57 | -1.19 | 0.2353 | 536 |
| SEK | 0.41 | 1.18 | -0.50 | 0.6166 | 536 |

### Treasury carry and roll-down

At each month end every maturity $n$ is scored by its carry and roll-down over the next month if the curve does not move, per unit of duration (Koijen, Moskowitz, Pedersen and Vrugt 2018):

$$\frac{C_n}{D_n} = \frac{(y_n - r_f)\,h + D_{n-h}\,(y_n - y_{n-h})}{D_n}, \quad h = \tfrac{1}{12}.$$

The portfolio is long the top three of the seven maturities and short the bottom three, each position sized $\pm 1/(3 D_n)$ so each leg has a duration of one year and the whole has none.

**H3, bond carry and roll-down.** The duration-neutral portfolio earned -0.04% a year over fed funds after costs, with volatility 0.57% and a Sharpe ratio of -0.07, over 688 months from 1969 to 2026 (data through 2026-12-09). Each leg has one year of duration, so the returns are small in size; the Sharpe ratio is what to compare. The Newey-West t-statistic is -0.55; the unadjusted p-value, 0.5793, is not below 0.05. It earned 0.01% a year to 2008 and -0.15% after. Rank weights earned -0.06% (Sharpe -0.10). The 2Y was the maturity most often held long and the 30Y the one most often short.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar7/figures/bond_carry_growth-dark.png"><img src="reports/pillar7/figures/bond_carry_growth.png" alt="Cumulative excess return of the Treasury carry portfolio" width="100%"></picture>

|  | Return a year | Volatility | Sharpe | Worst drawdown | t (NW) | p |
|---|---|---|---|---|---|---|
| Top - bottom (headline) | -0.04% | 0.57% | -0.07 | -7.01% | -0.55 | 0.5793 |
| Rank weights | -0.06% | 0.62% | -0.10 | -8.00% | -0.76 | 0.4486 |
| Headline to 2008 | 0.01% | 0.64% | 0.01 | -4.89% | 0.07 | 0.9430 |
| Headline from 2009 | -0.15% | 0.41% | -0.37 | -3.79% | -1.68 | 0.0923 |
| Headline at 3x costs | -0.12% | 0.58% | -0.21 | -10.10% | -1.64 | 0.1002 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar7/figures/bond_positions-dark.png"><img src="reports/pillar7/figures/bond_positions.png" alt="Share of months each Treasury maturity was long or short" width="100%"></picture>

### Momentum

Cross-sectional momentum ranks the nine currencies on their excess return from twelve month ends ago to one month end ago and holds the top three against the bottom three. The trend portfolio (Moskowitz, Ooi and Pedersen 2012) holds each of up to sixteen series long or short by the sign of its 12-month excess return, with weight

$$w_{i,t} = \operatorname{sign}(r_{i,t-12:t})\,\frac{0.40}{N_t\,\hat\sigma_{i,t}},$$

where $\hat\sigma$ is an exponentially weighted volatility of daily excess returns (centre of mass 60 days).

**H4a, cross-sectional currency momentum.** The portfolio earned 1.1% a year after costs, with volatility 7.8% and a Sharpe ratio of 0.14, over 482 months from 1986 to 2026. The Newey-West t-statistic is 0.94; the unadjusted p-value, 0.3488, is not below 0.05. Without the skip month it earned 0.2% a year.

**H4b, volatility-scaled trend** (partly a replication: Pillar 4 already ran single-asset trend rules on most of these series, against buy-and-hold). The portfolio earned 8.1% a year after costs, with volatility 15.7% and a Sharpe ratio of 0.52, over 764 months from 1963 to 2026. The Newey-West t-statistic is 4.35; the unadjusted p-value, below 0.0001, is below 0.05. Currencies alone earned 11.8% a year (Sharpe 0.46); Treasury indices alone 7.0% (Sharpe 0.38). Data through 2026-10-01.

Three facts shape this result. First, the leverage cap of 4 scaled the portfolio down at 757 of 766 decisions: without it the median gross weight would have been 8.0, so in practice the portfolio runs at a gross weight of 4. Second, low-volatility Treasury indices get the largest weights: on average 73% of the gross weight sat in them. Third, the return came mostly before 2009: 10.7% a year to 2008 and 1.4% from 2009 (t 0.46), using the registered split at 2008-12-31. The rule and the cap were fixed in advance and are reported as run.

*Exploratory, not pre-registered.* A trend rule can earn an asset's own premium just by being long most of the time. Holding the same position sizes always long earned 1.3% a year (Sharpe 0.07), against 8.1% for the trend rule. The difference is what the timing added, before any allowance for having looked at it.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar7/figures/fx_momentum_growth-dark.png"><img src="reports/pillar7/figures/fx_momentum_growth.png" alt="Cumulative excess return of currency momentum portfolios" width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar7/figures/trend_growth-dark.png"><img src="reports/pillar7/figures/trend_growth.png" alt="Cumulative excess return of volatility-scaled trend portfolios" width="100%"></picture>

|  | Return a year | Volatility | Sharpe | Worst drawdown | t (NW) | p |
|---|---|---|---|---|---|---|
| Currency momentum (headline) | 1.1% | 7.8% | 0.14 | -35.2% | 0.94 | 0.3488 |
| Currency momentum, rank weights | 0.9% | 8.1% | 0.11 | -33.7% | 0.77 | 0.4416 |
| Currency momentum, no skip | 0.2% | 7.7% | 0.03 | -44.3% | 0.18 | 0.8586 |
| Trend, 16 series (headline) | 8.1% | 15.7% | 0.52 | -33.6% | 4.35 | 0.0000 |
| Trend, currencies only | 11.8% | 25.5% | 0.46 | -70.7% | 3.43 | 0.0006 |
| Trend, Treasury indices only | 7.0% | 18.2% | 0.38 | -43.5% | 3.12 | 0.0018 |
| Same sizes, always long (exploratory) | 1.3% | 17.4% | 0.07 | -87.7% | 0.53 | 0.5934 |

<!-- PILLAR7-SECTION:END -->

<!-- PILLAR9-SECTION:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

### Real data: five VaR and ES methods on 16 series and two books (step 9.5)

Run once, as pre-registered in [the pre-registration](docs/projects/pillar-9/PREREGISTRATION.md)
(tag `pillar9-preregistration`), from commit `11dd8cf` on data
through **2026-12-09**. Live FRED data: the numbers reproduce with your own free key
and will move as new data arrives. 99% VaR and 97.5% VaR and ES, one day ahead, first forecast
after 1,000 returns, GARCH refits every 21 days on an expanding window. Evaluation samples run
from 5,197 to 15,218 days per portfolio. Daily forecasts are
kept, dated, in the data folder; they are not committed.

| Method | Median breach rate | H1 rejected | H2 rejected | H3 rejected | H4 beats HS | H4 loses to HS |
|---|---|---|---|---|---|---|
| HS-250 | 1.49% | 18 of 18 | 18 of 18 | 3 of 18 | benchmark |  |
| EWMA-N | 1.70% | 18 of 18 | 17 of 18 | 17 of 18 | 4 of 18 | 0 |
| GARCH-t | 1.11% | 4 of 18 | 6 of 18 | 6 of 18 | 8 of 18 | 0 |
| FHS | 0.96% | 3 of 18 | 4 of 18 | 3 of 18 | 9 of 18 | 0 |
| GARCH-EVT | 0.92% | 3 of 18 | 3 of 18 | 2 of 18 | 9 of 18 | 0 |

- **H1** (conditional coverage of 99% VaR): 46 of 90 cells rejected after Holm (61 at a raw 5%). By method, out of 18: HS-250 18, EWMA-N 18, GARCH-t 4, FHS 3, GARCH-EVT 3.
- **H2** (dynamic quantile, simulated p-values): 48 of 90 cells rejected after Holm (68 at a raw 5%). By method, out of 18: HS-250 18, EWMA-N 17, GARCH-t 6, FHS 4, GARCH-EVT 3.
- **H3** (Acerbi-Szekely Z2 for 97.5% ES): 31 of 90 cells rejected after Holm (51 at a raw 5%). By method, out of 18: HS-250 3, EWMA-N 17, GARCH-t 6, FHS 3, GARCH-EVT 2.
- **H4** (FZ0 loss against HS-250): 30 of 72 comparisons significant after Holm; EWMA-N beats HS on 4 and loses on 0; GARCH-t beats HS on 8 and loses on 0; FHS beats HS on 9 and loses on 0; GARCH-EVT beats HS on 9 and loses on 0 (out of 18 each). The other 42 are not significant.

Section 1 expected HS and EWMA normal to fail coverage most often. They have 36 H1 rejections between them against 10 for the three GARCH methods together; the most rejected method is EWMA-N (18 of 18). It expected the GARCH methods to beat HS on FZ0 for most portfolios: they do so significantly in 26 of 54 comparisons.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar9/figures/real_breach_rates-dark.png"><img src="reports/pillar9/figures/real_breach_rates.png" alt="99% VaR breach rates by portfolio and method" width="100%"></picture>

Breach rates (99% VaR). `**` rejected by H1 after Holm, `*` rejected at a raw 5% only.

| Portfolio | Days | From | HS-250 | EWMA-N | GARCH-t | FHS | GARCH-EVT |
|---|---|---|---|---|---|---|---|
| EUR | 6,001 | 2002-12-26 | 1.43%** | 1.73%** | 0.95% | 1.03% | 0.95% |
| GBP | 12,474 | 1977-03-16 | 1.47%** | 2.00%** | 1.31%* | 0.64%** | 0.59%** |
| AUD | 9,784 | 1987-12-09 | 1.44%** | 2.02%** | 0.95% | 0.62%** | 0.58%** |
| NZD | 9,478 | 1989-03-01 | 1.37%** | 2.10%** | 1.02% | 0.66%* | 0.71%* |
| JPY | 12,474 | 1977-03-16 | 1.42%** | 1.44%** | 1.14% | 0.95% | 0.81% |
| CHF | 12,474 | 1977-03-16 | 1.51%** | 1.52%** | 0.71%* | 0.86% | 0.80%* |
| CAD | 12,474 | 1977-03-16 | 1.55%** | 1.83%** | 1.38%** | 1.19% | 1.13% |
| NOK | 7,525 | 1996-12-03 | 1.51%** | 1.82%** | 1.28%* | 1.16%* | 1.14%* |
| SEK | 7,539 | 1996-11-12 | 1.54%** | 1.63%** | 1.13% | 1.17% | 1.10% |
| UST2Y | 11,626 | 1980-06-09 | 1.43%** | 1.36%** | 0.50%** | 0.66%** | 0.65%** |
| UST3Y | 15,218 | 1966-01-07 | 1.55%** | 1.66%** | 1.13%* | 1.13%* | 1.10%* |
| UST5Y | 15,218 | 1966-01-07 | 1.61%** | 1.66%** | 1.26%* | 1.31%* | 1.14% |
| UST7Y | 13,348 | 1973-07-06 | 1.42%** | 1.72%** | 0.95% | 1.15% | 1.05% |
| UST10Y | 15,218 | 1966-01-07 | 1.54%** | 1.78%** | 1.52%** | 1.29%* | 1.28%* |
| UST20Y | 7,300 | 1997-10-01 | 1.53%** | 1.68%** | 1.10% | 0.93% | 0.92% |
| UST30Y | 10,454 | 1981-02-26 | 1.44%** | 1.58%** | 0.99% | 0.93% | 0.84% |
| Equal-risk book | 5,197 | 2006-02-09 | 1.79%** | 1.65%** | 0.94% | 0.98% | 0.90% |
| Trend book | 13,970 | 1967-02-07 | 1.46%** | 2.02%** | 1.30%** | 0.94% | 0.93% |

Acerbi-Szekely Z2 for 97.5% ES (0 when right, negative when risk is too low; H3 markers as above).

| Portfolio | Days | From | HS-250 | EWMA-N | GARCH-t | FHS | GARCH-EVT |
|---|---|---|---|---|---|---|---|
| EUR | 6,001 | 2002-12-26 | -0.245 | -0.428** | -0.047 | -0.014 | +0.008 |
| GBP | 12,474 | 1977-03-16 | -0.344** | -0.558** | -0.381** | +0.206 | +0.246 |
| AUD | 9,784 | 1987-12-09 | -0.271* | -0.620** | -0.138* | +0.208 | +0.188 |
| NZD | 9,478 | 1989-03-01 | -0.215 | -0.619** | -0.047 | +0.187 | +0.187 |
| JPY | 12,474 | 1977-03-16 | -0.299* | -0.273** | -0.203** | +0.029 | +0.063 |
| CHF | 12,474 | 1977-03-16 | -0.259* | -0.248** | +0.115 | +0.041 | +0.044 |
| CAD | 12,474 | 1977-03-16 | -0.278* | -0.473** | -0.308** | -0.199** | -0.150* |
| NOK | 7,525 | 1996-12-03 | -0.270* | -0.553** | -0.199* | -0.068 | -0.109 |
| SEK | 7,539 | 1996-11-12 | -0.313* | -0.428** | -0.061 | -0.052 | -0.059 |
| UST2Y | 11,626 | 1980-06-09 | -0.286* | -0.083 | +0.459 | +0.270 | +0.299 |
| UST3Y | 15,218 | 1966-01-07 | -0.318** | -0.282** | -0.089* | -0.155* | -0.139* |
| UST5Y | 15,218 | 1966-01-07 | -0.295** | -0.317** | -0.230** | -0.230** | -0.235** |
| UST7Y | 13,348 | 1973-07-06 | -0.266* | -0.366** | -0.010 | -0.103* | -0.121* |
| UST10Y | 15,218 | 1966-01-07 | -0.277* | -0.359** | -0.368** | -0.259** | -0.284** |
| UST20Y | 7,300 | 1997-10-01 | -0.254* | -0.316** | -0.068 | -0.009 | +0.033 |
| UST30Y | 10,454 | 1981-02-26 | -0.204 | -0.261** | +0.011 | +0.025 | +0.089 |
| Equal-risk book | 5,197 | 2006-02-09 | -0.374* | -0.307** | +0.054 | +0.042 | +0.051 |
| Trend book | 13,970 | 1967-02-07 | -0.298* | -0.521** | -0.279** | -0.039 | -0.028 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar9/figures/real_fz0-dark.png"><img src="reports/pillar9/figures/real_fz0.png" alt="Diebold-Mariano statistics on FZ0 loss against HS" width="100%"></picture>

Diebold-Mariano statistics on FZ0 loss against HS-250 (positive: the method scores better;
`**` significant after Holm across the 72 tests, `*` at a raw 5% only).

| Portfolio | EWMA-N | GARCH-t | FHS | GARCH-EVT |
|---|---|---|---|---|
| EUR | +1.17 | +2.79* | +2.68* | +2.71* |
| GBP | +3.26** | +3.42** | +3.47** | +3.40** |
| AUD | +1.79 | +4.22** | +3.62** | +3.66** |
| NZD | -0.67 | +2.69* | +2.02* | +2.04* |
| JPY | +3.40** | +2.11* | +2.52* | +2.55* |
| CHF | +3.23* | +3.36** | +3.54** | +3.55** |
| CAD | +2.90* | +4.06** | +4.18** | +4.29** |
| NOK | +1.64 | +3.40** | +3.36** | +3.34** |
| SEK | +2.39* | +4.38** | +4.27** | +4.31** |
| UST2Y | +3.45** | -0.26 | +1.35 | +1.22 |
| UST3Y | +2.45* | +1.18 | +1.42 | +1.50 |
| UST5Y | +2.04* | +1.44 | +1.67 | +1.59 |
| UST7Y | +2.32* | +3.76** | +3.64** | +3.63** |
| UST10Y | +2.05* | +0.79 | +1.34 | +1.26 |
| UST20Y | +1.72 | +2.78* | +2.71* | +2.72* |
| UST30Y | +2.02* | +3.09* | +3.01* | +2.96* |
| Equal-risk book | +2.99* | +3.19* | +3.25** | +3.28** |
| Trend book | +4.78** | +6.05** | +6.60** | +6.62** |

#### Exploratory (section 6; no family-wise claims)

Share of refits that failed and kept the previous fit (GARCH-t, whose fits FHS shares, and
GARCH-EVT, which also fails when the GPD tail cannot be fitted), where any did:

| Portfolio | GARCH-t, registered | GARCH-EVT, registered | GARCH-t, boundary | GARCH-EVT, boundary | GARCH-t, egarch | GARCH-EVT, egarch |
|---|---|---|---|---|---|---|
| GBP | 37.7% | 37.7% | 0.0% | 0.0% | 0.0% | 0.0% |
| JPY | 36.2% | 36.2% | 0.0% | 0.0% | 0.0% | 0.0% |
| UST2Y | 0.2% | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% |
| UST5Y | 0.1% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% |
| UST7Y | 0.3% | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% |
| UST10Y | 0.4% | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% |
| UST30Y | 5.7% | 5.7% | 0.0% | 0.0% | 0.0% | 0.0% |
| Trend book | 21.5% | 21.5% | 0.0% | 0.0% | 0.0% | 0.0% |

The registered run against the boundary-fit run and EGARCH-t in place of GARCH-t (GARCH-t, FHS
and GARCH-EVT only; raw 5% counts):

| Run | Failed refits (GARCH methods) | H1 raw rejections | H3 raw rejections | Beats HS at raw 5% |
|---|---|---|---|---|
| registered | 6.6% | 25 of 54 | 19 of 54 | 42 of 54 |
| boundary | 0.0% | 25 of 54 | 19 of 54 | 42 of 54 |
| egarch | 0.0% | 26 of 54 | 4 of 54 | 53 of 54 |

Basel traffic light, calendar years with at least 200 scored days, all 18 portfolios:

| Method | Portfolio-years | Yellow | Red | Red share |
|---|---|---|---|---|
| HS-250 | 786 | 221 | 25 | 3.2% |
| EWMA-N | 786 | 344 | 11 | 1.4% |
| GARCH-t | 786 | 143 | 1 | 0.1% |
| FHS | 786 | 109 | 1 | 0.1% |
| GARCH-EVT | 786 | 98 | 0 | 0.0% |

Median breach rate across portfolios by period:

| Period | Portfolios | HS-250 | EWMA-N | GARCH-t | FHS | GARCH-EVT |
|---|---|---|---|---|---|---|
| 1960s | 4 | 1.91% | 1.96% | 1.46% | 1.46% | 1.31% |
| 1970s | 9 | 1.73% | 1.72% | 1.57% | 1.29% | 1.14% |
| 1980s | 13 | 1.16% | 1.87% | 1.39% | 1.08% | 0.97% |
| 1990s | 16 | 1.49% | 1.77% | 1.06% | 0.88% | 0.84% |
| 2000s | 18 | 1.69% | 1.52% | 1.02% | 0.92% | 0.86% |
| 2010s | 18 | 1.34% | 1.58% | 0.84% | 0.74% | 0.74% |
| 2020s | 18 | 1.53% | 1.85% | 1.10% | 1.04% | 1.01% |
| before 2008 | 18 | 1.45% | 1.79% | 1.14% | 1.00% | 0.92% |
| from 2008 | 18 | 1.52% | 1.67% | 0.98% | 0.87% | 0.83% |

Stress windows for the two books and three single series (losses positive; breaches of each
method's 99% VaR inside the window against the 1% expected):

| Portfolio | Window | Loss | Worst day | Max drawdown | HS-250 | EWMA-N | GARCH-t | FHS | GARCH-EVT | Expected |
|---|---|---|---|---|---|---|---|---|---|---|
| EUR | 2008 crisis | 5.1% | 2.96% | 15.5% | 6 | 2 | 2 | 2 | 2 | 0.8 |
| EUR | March 2020 | -1.3% | 1.76% | 6.5% | 5 | 1 | 2 | 2 | 2 | 0.5 |
| EUR | 2022 rates shock | 12.7% | 1.53% | 16.3% | 5 | 4 | 3 | 3 | 3 | 2.1 |
| JPY | 1994 bond rout | -9.9% | 1.77% | 4.5% | 1 | 2 | 1 | 1 | 1 | 2.1 |
| JPY | 2008 crisis | -19.7% | 2.67% | 7.8% | 3 | 1 | 1 | 1 | 1 | 0.8 |
| JPY | March 2020 | -4.0% | 1.65% | 8.0% | 5 | 0 | 0 | 0 | 0 | 0.5 |
| JPY | 2022 rates shock | 22.5% | 2.58% | 24.1% | 9 | 7 | 6 | 6 | 6 | 2.1 |
| UST10Y | 1994 bond rout | 9.5% | 2.68% | 10.8% | 7 | 6 | 8 | 6 | 6 | 2.1 |
| UST10Y | 2008 crisis | -15.6% | 1.97% | 5.2% | 3 | 1 | 0 | 0 | 0 | 0.8 |
| UST10Y | March 2020 | -9.1% | 2.75% | 6.0% | 3 | 2 | 0 | 0 | 0 | 0.5 |
| UST10Y | 2022 rates shock | 18.3% | 2.33% | 19.4% | 11 | 6 | 5 | 4 | 5 | 2.1 |
| Equal-risk book | 2008 crisis | -1.0% | 1.49% | 6.3% | 6 | 2 | 2 | 2 | 2 | 0.8 |
| Equal-risk book | March 2020 | -2.4% | 1.39% | 4.8% | 4 | 3 | 3 | 4 | 4 | 0.5 |
| Equal-risk book | 2022 rates shock | 11.3% | 1.13% | 12.0% | 10 | 5 | 3 | 2 | 2 | 2.1 |
| Trend book | 1994 bond rout | -9.4% | 2.61% | 6.3% | 5 | 4 | 2 | 1 | 1 | 2.1 |
| Trend book | 2008 crisis | -26.0% | 5.70% | 9.7% | 5 | 3 | 3 | 1 | 1 | 0.8 |
| Trend book | March 2020 | -15.2% | 3.16% | 6.6% | 2 | 0 | 0 | 0 | 0 | 0.5 |
| Trend book | 2022 rates shock | -55.1% | 4.02% | 11.9% | 9 | 3 | 0 | 0 | 0 | 2.1 |

Ten-day risk on non-overlapping blocks, all portfolios pooled: square-root-of-time against the
10-day VaR simulated forward from each GARCH method's own fit:

| Method | 10-day VaR | Blocks | Breach rate | Kupiec rejected (raw 5%) | Median VaR / rule |
|---|---|---|---|---|---|
| HS-250 | square-root-of-time | 19,767 | 1.16% | 2 of 18 | 1.00 |
| EWMA-N | square-root-of-time | 19,767 | 1.81% | 12 of 18 | 1.00 |
| GARCH-t | square-root-of-time | 19,767 | 1.19% | 7 of 18 | 1.00 |
| GARCH-t | simulated | 19,767 | 1.21% | 7 of 18 | 0.98 |
| FHS | square-root-of-time | 19,767 | 1.00% | 6 of 18 | 1.00 |
| FHS | simulated | 19,767 | 1.32% | 5 of 18 | 0.93 |
| GARCH-EVT | square-root-of-time | 19,767 | 0.97% | 4 of 18 | 1.00 |
| GARCH-EVT | simulated | 19,767 | 1.28% | 5 of 18 | 0.93 |

Correlation of the 16 series, calm days against the stress windows, and Longin-Solnik
exceedance correlations (pairs with at least 30 joint exceedances):

| Pairs | Number | Calm | Stress windows | Both in lower 5% | Both in upper 5% |
|---|---|---|---|---|---|
| FX-FX | 36 | +0.51 | +0.50 | +0.32 (36 pairs) | +0.57 (36 pairs) |
| FX-UST | 63 | +0.07 | +0.06 | +0.20 (62 pairs) | +0.08 (46 pairs) |
| UST-UST | 21 | +0.84 | +0.84 | +0.55 (21 pairs) | +0.59 (21 pairs) |

Copulas on the GARCH-t residuals of the 16 series, and the equal-risk book's one-day risk with
FHS margins:

| Copula | nu | AIC | P(all 16 below their 1% quantile) | Book 99% VaR | Book 97.5% ES |
|---|---|---|---|---|---|
| Gaussian |  | -151,976 | 7.95e-08 | 0.530% | 0.537% |
| t | 13.7 | -155,559 | 2.13e-06 | 0.547% | 0.559% |

Curve shocks and reverse stress for an equal-risk book of the seven par bonds (losses as a share
of book value):

| Scenario | Days | Loss | Distance (sd) | Level share |
|---|---|---|---|---|
| level +3 sd | 1 | +0.96% | 3.00 | 100% |
| level -3 sd | 1 | -0.98% | 3.00 | 100% |
| slope +3 sd | 1 | +0.03% | 3.00 | 0% |
| slope -3 sd | 1 | -0.03% | 3.00 | 0% |
| curvature +3 sd | 1 | +0.01% | 3.00 | 0% |
| curvature -3 sd | 1 | -0.01% | 3.00 | 0% |
| reverse stress (99% region) | 1 | +1.38% | 4.30 | 100% |
| level +3 sd | 10 | +3.00% | 3.00 | 100% |
| level -3 sd | 10 | -3.14% | 3.00 | 100% |
| slope +3 sd | 10 | +0.08% | 3.00 | 0% |
| slope -3 sd | 10 | -0.09% | 3.00 | 0% |
| curvature +3 sd | 10 | +0.04% | 3.00 | 0% |
| curvature -3 sd | 10 | -0.05% | 3.00 | 0% |
| reverse stress (99% region) | 10 | +4.26% | 4.30 | 100% |

### Step 9.2: how much can a backtest tell? (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar9`. Every number
below is computed by that command. Each market is a GARCH(1,1) with unit-variance t(6) shocks,
so the true volatility of every day is known and nothing is estimated. The oracle forecast
uses it; four alternatives are wrong in known ways. 2,000 markets per sample length.

Breaches $I_t = \mathbf{1}[r_t < -\mathrm{VaR}_t]$ at 99%. Expected shortfall at 97.5% is
tested with Acerbi and Szekely's

$$Z_2 = \sum_{t=1}^{T} \frac{r_t I_t}{T\,(1-a)\,\mathrm{ES}_t} + 1,$$

which is zero on average when VaR and ES are right and negative when risk is too low. Its
critical values are simulated under each forecast's own predictive law.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar9/figures/backtest_power-dark.png"><img src="reports/pillar9/figures/backtest_power.png" alt="rejection rate of each backtest for each forecast at 250 and 1000 days" width="100%"></picture>

**Share of samples rejected at 5%, 250 days** (traffic light: share not green):

| forecast | Kupiec | Christoffersen independence | Christoffersen conditional coverage | Dynamic quantile | Traffic light not green | Acerbi-Szekely Z2 |
|---|---|---|---|---|---|---|
| Oracle (true GARCH-t) | 10.7% | 1.3% | 0.9% | 10.6% | 11.2% | 5.1% |
| Normal, true volatility | 10.2% | 1.8% | 4.8% | 21.3% | 30.2% | 15.3% |
| Oracle x 0.8 | 35.8% | 2.1% | 24.3% | 47.4% | 68.1% | 68.3% |
| Constant volatility (t) | 36.6% | 4.3% | 10.8% | 25.7% | 20.9% | 17.2% |
| Historical simulation 250d | 22.8% | 5.7% | 13.0% | 42.4% | 35.6% | 22.7% |

**1,000 days:**

| forecast | Kupiec | Christoffersen independence | Christoffersen conditional coverage | Dynamic quantile | Traffic light not green | Acerbi-Szekely Z2 |
|---|---|---|---|---|---|---|
| Oracle (true GARCH-t) | 5.9% | 1.6% | 2.5% | 10.5% | 9.2% | 5.6% |
| Normal, true volatility | 31.1% | 1.4% | 18.2% | 29.0% | 50.1% | 25.0% |
| Oracle x 0.8 | 91.9% | 1.9% | 83.5% | 84.9% | 97.7% | 99.6% |
| Constant volatility (t) | 36.5% | 17.6% | 34.9% | 50.3% | 26.4% | 23.2% |
| Historical simulation 250d | 36.4% | 14.2% | 32.5% | 81.9% | 60.2% | 24.3% |

**2,500 days:**

| forecast | Kupiec | Christoffersen independence | Christoffersen conditional coverage | Dynamic quantile | Traffic light not green | Acerbi-Szekely Z2 |
|---|---|---|---|---|---|---|
| Oracle (true GARCH-t) | 4.2% | 1.4% | 2.4% | 9.8% | 5.7% | 5.0% |
| Normal, true volatility | 56.1% | 1.2% | 47.9% | 46.4% | 75.0% | 43.3% |
| Oracle x 0.8 | 99.9% | 1.9% | 99.7% | 99.5% | 100.0% | 100.0% |
| Constant volatility (t) | 38.0% | 35.3% | 47.7% | 75.6% | 32.1% | 27.7% |
| Historical simulation 250d | 76.5% | 24.4% | 74.5% | 97.7% | 93.0% | 44.4% |

**FZ0 comparative backtest** (Diebold-Mariano on the Fissler-Ziegel FZ0 loss of 97.5% VaR and
ES, 5% two-sided; 2,000 markets):

| comparison | favours oracle, 1,000d | favours the other, 1,000d | favours oracle, 2,500d | favours the other, 2,500d |
|---|---|---|---|---|
| Oracle vs Normal, true volatility | 5.7% | 1.5% | 15.2% | 0.1% |
| Oracle vs Oracle x 0.8 | 49.5% | 0.0% | 90.8% | 0.0% |
| Oracle vs Constant volatility (t) | 69.0% | 0.0% | 96.8% | 0.0% |
| Oracle vs Historical simulation 250d | 65.6% | 0.0% | 96.5% | 0.0% |

- Size: on the oracle, the five formal tests reject 0.9% to 10.7% of samples at a nominal 5% across 250, 1,000, 2,500 days. Above 7.5% at every length (chi-square critical values): Dynamic quantile (9.8% to 10.6%). Below 2.5% at every length: Christoffersen independence (1.3% to 1.6%). The traffic light is not a 5% test: it flags 11.2% of correct one-year samples.
- Tails that are too thin: Kupiec rejects the normal forecast with the true volatility in 10% of one-year samples (the oracle: 11%) and 56% of 2,500-day samples.
- Risk that is 20% too low: Kupiec rejects it in 36% of one-year samples and Z2 in 68%.
- Historical simulation at 1,000 days: DQ, which also looks at clustering, rejects it in 82% of samples and Kupiec in 36%.
- FZ0 comparison: with two equally good forecasts the Diebold-Mariano test rejects 4.5% at 1,000 days, 4.7% at 2,500 days. It prefers the oracle to the normal forecast with the true volatility in 6% of samples at 1,000 days, 15% of samples at 2,500 days.

**DQ with simulated critical values** (registered for H2 and checked here before any real
data): iid Bernoulli(1%) hit sequences regressed on the forecast's own VaR path, 1,000
draws per sample and 1,000 markets. On the oracle it rejects 3.9% to
5.5% of samples at a nominal 5%, against 9.4% to 10.5% with
chi-square critical values.

|  | Forecast | Critical values | 250 days | 1,000 days | 2,500 days |
|---|---|---|---|---|---|
| 0 | Oracle (true GARCH-t) | chi-square | 10.0% | 9.4% | 10.5% |
| 1 | Oracle (true GARCH-t) | simulated | 4.8% | 3.9% | 5.5% |
| 2 | Normal, true volatility | chi-square | 19.6% | 25.6% | 47.1% |
| 3 | Normal, true volatility | simulated | 7.2% | 12.6% | 32.3% |
| 4 | Oracle x 0.8 | chi-square | 43.1% | 84.4% | 99.6% |
| 5 | Oracle x 0.8 | simulated | 18.1% | 71.3% | 98.6% |
| 6 | Constant volatility (t) | chi-square | 25.0% | 51.4% | 75.5% |
| 7 | Constant volatility (t) | simulated | 19.5% | 44.4% | 71.3% |
| 8 | Historical simulation 250d | chi-square | 43.2% | 81.5% | 98.0% |
| 9 | Historical simulation 250d | simulated | 30.2% | 68.8% | 96.0% |


### Step 9.3: horizons, joint crashes and curve stress (simulation)

Same rules: simulated markets, fixed seeds, every number generated by `qrf study pillar9`.

**Square-root-of-time.** Basel's old rule scales 1-day VaR by $\sqrt{h}$, which is exact only
for independent normal returns. Under GARCH(1,1) ($\alpha = 0.08$, $\beta = 0.90$) the true
10-day risk is simulated forward from different starting volatilities. Its variance
follows the closed form

$$\mathrm{Var}_t\Big(\sum_{k=1}^{h} r_{t+k}\Big)
= h\bar v + (\sigma_{t+1}^2 - \bar v)\,\frac{1 - p^h}{1 - p},$$

but the quantile also depends on how the shocks' tails add up and on volatility that is itself
random.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar9/figures/sqrt_time-dark.png"><img src="reports/pillar9/figures/sqrt_time.png" alt="ratio of true 10-day risk to the square-root-of-time scaled 1-day risk" width="100%"></picture>

**Joint crashes.** Four assets with identical t(5) margins and the same pairwise correlation,
joined by a Gaussian or a t(4) copula, held in an equal-weight book.
The t copula has tail dependence
$\lambda = 2\,t_{\nu+1}\big(-\sqrt{(\nu+1)(1-\rho)/(1+\rho)}\big)$; the Gaussian has none.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar9/figures/joint_crash-dark.png"><img src="reports/pillar9/figures/joint_crash.png" alt="probability that all four assets crash together, Gaussian vs t copula" width="100%"></picture>

Joint-crash probabilities come from the multivariate normal and t CDFs; the book's VaR and ES
from one million simulated days.

| correlation | joint crash, Gaussian | joint crash, t | VaR99, Gaussian (%) | VaR99, t (%) | ES97.5, Gaussian (%) | ES97.5, t (%) |
|---|---|---|---|---|---|---|
| 0.1 | 2.94e-07 | 8.31e-05 | 0.837 | 0.897 | 0.858 | 0.945 |
| 0.3 | 1.47e-05 | 3.12e-04 | 1.029 | 1.086 | 1.055 | 1.137 |
| 0.5 | 1.49e-04 | 8.44e-04 | 1.187 | 1.233 | 1.225 | 1.293 |
| 0.7 | 7.77e-04 | 1.97e-03 | 1.347 | 1.383 | 1.396 | 1.450 |
| 0.9 | 3.21e-03 | 4.59e-03 | 1.494 | 1.502 | 1.556 | 1.576 |

**Curve stress.** A synthetic seven-tenor Treasury curve driven by level, slope and curvature
factors; an equal-risk book of par bonds. PCA shocks of 3 daily standard
deviations, against the reverse stress search: the worst loss among scenarios with
$x'\Sigma^{-1}x \le k^2$, where $k^2$ is the 99% quantile of $\chi^2_7$ (Breuer et al. 2009).

| scenario | days | loss (bp of book) | Mahalanobis distance | share along the level factor |
|---|---|---|---|---|
| level +3 sd | 1 | 49.4 | 3.00 | 100.0% |
| level -3 sd | 1 | -50.0 | 3.00 | 100.0% |
| slope +3 sd | 1 | 2.0 | 3.00 | 0.0% |
| slope -3 sd | 1 | -2.3 | 3.00 | 0.0% |
| curvature +3 sd | 1 | 0.0 | 3.00 | 0.0% |
| curvature -3 sd | 1 | -0.1 | 3.00 | 0.0% |
| reverse stress (99% region) | 1 | 70.7 | 4.30 | 99.9% |
| level +3 sd | 10 | 154.5 | 3.00 | 100.0% |
| level -3 sd | 10 | -159.8 | 3.00 | 100.0% |
| slope +3 sd | 10 | 5.4 | 3.00 | 0.0% |
| slope -3 sd | 10 | -8.1 | 3.00 | 0.0% |
| curvature +3 sd | 10 | 0.1 | 3.00 | 0.0% |
| curvature -3 sd | 10 | -0.2 | 3.00 | 0.0% |
| reverse stress (99% region) | 10 | 220.0 | 4.30 | 99.9% |

- Square-root-of-time, 99% VaR: from a quarter of the long-run variance the true 10-day VaR is 1.16 times the scaled 1-day number with normal shocks and 1.08 with t(6) shocks; from four times the long-run variance it is 1.01 and 0.94.
- Joint crashes at correlation 0.5: all four assets fall below their 1% quantile together on 0.015% of days under the Gaussian copula and 0.084% under the t copula (5.7 times as often). The equal-weight book's 99% VaR: 1.19% against 1.23%. The simulated joint-crash counts are within 2.5 binomial standard errors of the CDF values.
- Curve stress: the worst scenario inside the 99% plausibility region loses 70.7 bp in a day against 49.4 bp for a 3 sd level shock; 99.9% of the scenario lies along the level factor.

<!-- PILLAR9-SECTION:END -->

<!-- PILLAR10-SECTION:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

### Step 10.6: which allocation method survives on real data?

Pre-registered in [the Pillar 10 pre-registration](docs/projects/pillar-10/PREREGISTRATION.md)
(tag `pillar10-preregistration`) before any number below existed. Regenerate with
`uv run qrf study pillar10-real` (your own free FRED key; live data, so the numbers move as new
data arrives). Data through 2026-10-01. Eight long-only methods on nine currencies
and seven Treasury par-bond indices, monthly, each estimated from the last 60 monthly excess
returns, filled the next day through the Pillar 4 engine with Pillar 7 costs. Tests use the
543 months from 1981-06-30 to 2026-08-31 on which every method
held positions. Optimiser or Cholesky failures (previous weights kept): 0.

These series were used before by Pillars 2, 4, 6, 7 and 11 (pre-registration section 2), so
this is not a fresh test of the past. The clean test is the forward holdout: decisions from
2027-01-01, opened once, not before 2029-01-01.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar10/figures/real_wealth-dark.png"><img src="reports/pillar10/figures/real_wealth.png" alt="cumulative net excess return of the eight methods" width="100%"></picture>

**H1: net Sharpe ratio against 1/N** (annualised; Ledoit-Wolf 2008 test, two-sided, Holm
across the 7 methods):

| method | Sharpe | 1/N Sharpe | difference | p | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| inverse vol | 0.31 | 0.28 | +0.03 | 0.555 | 1.000 | not significant |
| min variance (sample) | 0.18 | 0.28 | -0.10 | 0.421 | 1.000 | not significant |
| min variance (Ledoit-Wolf) | 0.18 | 0.28 | -0.10 | 0.359 | 1.000 | not significant |
| min variance (OAS) | 0.17 | 0.28 | -0.11 | 0.319 | 1.000 | not significant |
| shrunk mean-variance | -0.01 | 0.28 | -0.29 | 0.016 | 0.115 | not significant |
| ERC | 0.29 | 0.28 | +0.01 | 0.850 | 1.000 | not significant |
| HRP | 0.26 | 0.28 | -0.02 | 0.835 | 1.000 | not significant |

- **H1.** None of the 7 methods beats 1/N after Holm. Before the adjustment 1 had p below 0.05 (shrunk mean-variance).
- **H2.** The best method on the full history is inverse vol (net Sharpe 0.31). Counting 1.4 effective trials, its deflated Sharpe ratio is 0.98, above 0.95, so it counts as significant: its Sharpe ratio is above zero even after allowing for the trials. That says nothing about beating 1/N, which is what H1 tests.
- **H3.** The probability of backtest overfitting from picking the in-sample best of the eight is 0.54.
- Expected in advance: minimum variance and HRP beat 1/N. Their Sharpe differences against 1/N are min variance (sample) -0.10 (not significant), HRP -0.02 (not significant).
- Expected: minimum variance concentrates in the 2-year index. Its average 2-year weight is 83%.
- Expected: shrunk mean-variance trades most. It trades 3.6 times NAV a year; the most active method is shrunk mean-variance (3.6 times).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar10/figures/real_sharpe-dark.png"><img src="reports/pillar10/figures/real_sharpe.png" alt="net Sharpe ratio by method, full history and before and after 2008" width="100%"></picture>

**Reported alongside** (no decision rests on these; turnover is traded notional per year as a
multiple of NAV, drift trades included; weights are averages over decisions; bond risk share
uses each window's sample covariance):

| method | sharpe | vol_ann | max_drawdown | sharpe to 2008 | sharpe from 2009 | turnover a year | assets held | max weight | bond weight | bond risk share |
|---|---|---|---|---|---|---|---|---|---|---|
| 1/N | 0.28 | 5.6% | -25.3% | 0.46 | 0.00 | 0.87 | 13.7 | 8% | 48% | 37% |
| inverse vol | 0.31 | 4.2% | -18.1% | 0.49 | -0.02 | 0.73 | 13.7 | 24% | 66% | 57% |
| min variance (sample) | 0.18 | 2.2% | -13.7% | 0.29 | -0.10 | 0.43 | 3.0 | 85% | 83% | 83% |
| min variance (Ledoit-Wolf) | 0.18 | 2.6% | -14.3% | 0.29 | -0.04 | 0.68 | 5.5 | 46% | 74% | 66% |
| min variance (OAS) | 0.17 | 2.6% | -14.2% | 0.29 | -0.09 | 0.63 | 5.2 | 49% | 75% | 67% |
| shrunk mean-variance | -0.01 | 6.2% | -27.7% | 0.03 | -0.09 | 3.63 | 4.5 | 49% | 55% | 50% |
| ERC | 0.29 | 4.2% | -17.8% | 0.46 | -0.02 | 0.84 | 13.7 | 24% | 60% | 48% |
| HRP | 0.26 | 3.0% | -13.2% | 0.41 | -0.07 | 0.94 | 13.7 | 49% | 77% | 77% |

**Net Sharpe by cost level** (one-way costs: FX 1 bp, Treasuries 2 bp at 1x):

| method | x0 | x1 | x2 | x3 |
|---|---|---|---|---|
| 1/N | 0.29 | 0.28 | 0.28 | 0.28 |
| inverse vol | 0.31 | 0.31 | 0.31 | 0.30 |
| min variance (sample) | 0.18 | 0.18 | 0.18 | 0.18 |
| min variance (Ledoit-Wolf) | 0.19 | 0.18 | 0.18 | 0.18 |
| min variance (OAS) | 0.18 | 0.17 | 0.17 | 0.17 |
| shrunk mean-variance | 0.00 | -0.01 | -0.02 | -0.03 |
| ERC | 0.29 | 0.29 | 0.29 | 0.29 |
| HRP | 0.27 | 0.26 | 0.26 | 0.25 |

**Exploratory sensitivities** (not pre-registered tests; unadjusted p-values against 1/N in
the same variant):

| method | variant | sharpe | difference | p_value | months |
|---|---|---|---|---|---|
| 1/N | 120-month window | 0.18 |  |  | 483 |
| inverse vol | 120-month window | 0.24 | +0.06 | 0.139 | 483 |
| min variance (sample) | 120-month window | 0.41 | +0.23 | 0.089 | 483 |
| min variance (Ledoit-Wolf) | 120-month window | 0.34 | +0.16 | 0.167 | 483 |
| min variance (OAS) | 120-month window | 0.35 | +0.17 | 0.166 | 483 |
| shrunk mean-variance | 120-month window | 0.21 | +0.03 | 0.784 | 483 |
| ERC | 120-month window | 0.25 | +0.07 | 0.065 | 483 |
| HRP | 120-month window | 0.30 | +0.12 | 0.243 | 483 |
| 1/N | expanding window | 0.28 |  |  | 543 |
| inverse vol | expanding window | 0.30 | +0.02 | 0.514 | 543 |
| min variance (sample) | expanding window | 0.19 | -0.08 | 0.499 | 543 |
| min variance (Ledoit-Wolf) | expanding window | 0.19 | -0.09 | 0.452 | 543 |
| min variance (OAS) | expanding window | 0.20 | -0.08 | 0.485 | 543 |
| shrunk mean-variance | expanding window | 0.02 | -0.26 | 0.022 | 543 |
| ERC | expanding window | 0.27 | -0.01 | 0.826 | 543 |
| HRP | expanding window | 0.26 | -0.02 | 0.814 | 543 |
| 1/N | unconstrained | 0.28 |  |  | 543 |
| min variance (sample) | unconstrained | -0.05 | -0.33 | 0.107 | 543 |
| shrunk mean-variance | unconstrained | 0.05 | -0.23 | 0.292 | 543 |
| 1/N | EWMA covariance | 0.28 |  |  | 543 |
| min variance (EWMA) | EWMA covariance | 0.15 | -0.13 | 0.260 | 543 |
| ERC (EWMA) | EWMA covariance | 0.29 | +0.01 | 0.896 | 543 |
| HRP (EWMA) | EWMA covariance | 0.29 | +0.01 | 0.939 | 543 |
| 1/N | Treasuries only | 0.21 |  |  | 626 |
| inverse vol | Treasuries only | 0.18 | -0.03 | 0.498 | 626 |
| min variance (sample) | Treasuries only | 0.12 | -0.09 | 0.240 | 626 |
| min variance (Ledoit-Wolf) | Treasuries only | 0.12 | -0.09 | 0.208 | 626 |
| min variance (OAS) | Treasuries only | 0.11 | -0.10 | 0.210 | 626 |
| shrunk mean-variance | Treasuries only | 0.06 | -0.15 | 0.006 | 626 |
| ERC | Treasuries only | 0.18 | -0.03 | 0.505 | 626 |
| HRP | Treasuries only | 0.16 | -0.05 | 0.446 | 626 |
| 1/N | currencies only | 0.12 |  |  | 476 |
| inverse vol | currencies only | 0.11 | -0.01 | 0.748 | 476 |
| min variance (sample) | currencies only | 0.02 | -0.10 | 0.343 | 476 |
| min variance (Ledoit-Wolf) | currencies only | 0.02 | -0.10 | 0.282 | 476 |
| min variance (OAS) | currencies only | 0.02 | -0.10 | 0.299 | 476 |
| shrunk mean-variance | currencies only | -0.10 | -0.22 | 0.032 | 476 |
| ERC | currencies only | 0.09 | -0.02 | 0.519 | 476 |
| HRP | currencies only | 0.08 | -0.04 | 0.520 | 476 |

By variant: 120-month window, 7 of 7 above 1/N and 0 with unadjusted p below 0.05; expanding window, 1 of 7 above 1/N and 1 with unadjusted p below 0.05; unconstrained, 0 of 2 above 1/N and 0 with unadjusted p below 0.05; EWMA covariance, 2 of 3 above 1/N and 0 with unadjusted p below 0.05; Treasuries only, 0 of 7 above 1/N and 1 with unadjusted p below 0.05; currencies only, 0 of 7 above 1/N and 1 with unadjusted p below 0.05. Largest gross exposure of the unconstrained methods: min variance (sample) 8.0x, shrunk mean-variance 16.6x.

**Curve models** (Treasury par curve, 1993-10-01 to 2026-12-03,
8294 days with every tenor from 3 months to 20 years; 3
days dropped for a missing tenor). Daily Svensson fits to par yields failed to converge on
533 days. The median fit error over all years is
1.5 bp (worst year 1999: 6.0 bp).
The first three principal components of daily changes explain 78.5%,
12.4% and 4.9% of the variance. The comparison with the Federal Reserve's
GSW curve was skipped: there is no GSW collector in the warehouse.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar10/figures/real_curve_factors-dark.png"><img src="reports/pillar10/figures/real_curve_factors.png" alt="Nelson-Siegel factor paths and Svensson fit error by year" width="100%"></picture>

**Short rates** (monthly 3-month Treasury yield, 1981-09 to 2026-12,
544 months; 1 quote of 0.00% floored at 0.005% for CIR
only).
Standard errors from the observed information. Rates are decimals per year. These describe the
series; they are not pricing models.

| model | kappa | kappa_se | theta | theta_se | sigma | sigma_se | half_life_years |
|---|---|---|---|---|---|---|---|
| Vasicek | 0.2220 | 0.0570 | 0.0275 | 0.0083 | 0.0117 | 0.0004 | 3.1222 |
| CIR | 0.1135 | 0.0484 | 0.0173 | 0.0075 | 0.0620 | 0.0019 | 6.1063 |

CIR meets the Feller condition. Log
likelihoods: Vasicek 2325.3, CIR 2539.0 (CIR on the
floored series).

**Factor exposures** (monthly; betas with Newey-West t-statistics in brackets; curve factors are
changes in percentage points, FX factors are log excess returns). Descriptive only:

| series | alpha | level | slope | curvature | dollar | carry | R2 |
|---|---|---|---|---|---|---|---|
| 1/N | 0.001 (+4.4) | -0.027 (-15.9) | -0.014 (-11.4) | 0.004 (+2.9) | 0.534 (+33.6) | -0.020 (-1.3) | 0.88 |
| inverse vol | 0.001 (+4.8) | -0.026 (-22.4) | -0.011 (-13.1) | -0.000 (-0.1) | 0.303 (+24.9) | -0.019 (-1.6) | 0.87 |
| min variance (sample) | 0.000 (+2.5) | -0.015 (-19.7) | -0.000 (-0.7) | -0.005 (-8.4) | 0.050 (+7.6) | 0.002 (+0.3) | 0.76 |
| min variance (Ledoit-Wolf) | 0.000 (+1.6) | -0.017 (-16.7) | -0.002 (-2.6) | -0.004 (-4.6) | 0.121 (+11.6) | 0.003 (+0.3) | 0.71 |
| min variance (OAS) | 0.000 (+1.5) | -0.017 (-15.9) | -0.002 (-2.1) | -0.004 (-5.1) | 0.112 (+11.5) | 0.003 (+0.3) | 0.71 |
| shrunk mean-variance | -0.001 (-0.8) | -0.023 (-3.9) | -0.017 (-5.6) | 0.002 (+0.7) | 0.324 (+5.3) | 0.110 (+1.5) | 0.38 |
| ERC | 0.001 (+3.8) | -0.024 (-19.7) | -0.010 (-11.4) | 0.001 (+0.7) | 0.330 (+25.9) | -0.018 (-1.6) | 0.85 |
| HRP | 0.000 (+3.0) | -0.022 (-21.1) | -0.006 (-8.7) | -0.003 (-4.0) | 0.116 (+11.0) | -0.021 (-2.2) | 0.81 |
| P7 FX carry | 0.000 (+1.0) | -0.002 (-0.8) | 0.002 (+1.4) | 0.001 (+0.5) | 0.012 (+0.5) | 0.952 (+43.6) | 0.89 |
| P7 bond carry | -0.000 (-2.7) | 0.000 (+0.3) | 0.000 (+0.3) | -0.001 (-1.6) | 0.001 (+0.2) | -0.001 (-0.2) | 0.05 |
| P7 FX momentum | 0.000 (+0.3) | -0.004 (-0.5) | -0.003 (-0.8) | 0.004 (+0.8) | -0.123 (-1.5) | 0.141 (+1.2) | 0.03 |
| P7 trend | 0.005 (+2.6) | -0.043 (-2.1) | -0.011 (-1.2) | 0.017 (+1.7) | -0.159 (-1.0) | -0.083 (-0.9) | 0.06 |

### Step 10.2: how much do estimated allocations lose? (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar10`. Every number
below is computed by that command. Following DeMiguel, Garlappi and Uppal (2009), each method
estimates its weights from a window of monthly returns drawn from a market whose true means
$\mu$ and covariance $\Sigma$ are known, and the weights are then valued with the truth:

$$\text{SR}(w) = \frac{w'\mu}{\sqrt{w'\Sigma w}}\sqrt{12}, \qquad \text{CE}(w) = 12\Big(w'\mu - \frac{\gamma}{2} w'\Sigma w\Big),\ \gamma = 5.$$

Two markets, both 16 assets with parameters written down by hand (no data was used):
*similar assets* (vols 14% to 22%, Sharpe ratios 0.25 to 0.45, all correlations 0.6) and
*bonds and currencies* (7 bond-like assets with vols 0.7% to 9% and correlations
$0.9^{|i-j|}$, 9 currencies at 9% vol with correlation 0.5, no cross-correlation). Windows of
2, 5, 10, 20, 50, 100, 250, 500 years, 200 windows each. All methods are long only and fully invested.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar10/figures/sharpe_by_window-dark.png"><img src="reports/pillar10/figures/sharpe_by_window.png" alt="mean true Sharpe ratio by estimation window and method" width="100%"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar10/figures/sharpe_spread_120-dark.png"><img src="reports/pillar10/figures/sharpe_spread_120.png" alt="spread of true Sharpe ratios from a 10-year window" width="100%"></picture>

**10-year window, similar assets** (beats 1/N: share of windows with a higher true Sharpe;
CE loss against the true long-only mean-variance portfolio; turnover between two independent
windows):

| method | mean Sharpe | 10th pct | 90th pct | beats 1/N | CE loss, % a year | turnover |
|---|---|---|---|---|---|---|
| 1/N | 0.45 | 0.45 | 0.45 | 0% | 0.24 | 0% |
| inverse vol | 0.44 | 0.44 | 0.44 | 0% | 0.31 | 3% |
| min variance (sample) | 0.33 | 0.31 | 0.34 | 0% | 1.41 | 34% |
| min variance (Ledoit-Wolf) | 0.33 | 0.32 | 0.35 | 0% | 1.36 | 32% |
| min variance (OAS) | 0.33 | 0.32 | 0.35 | 0% | 1.36 | 32% |
| shrunk mean-variance | 0.41 | 0.36 | 0.46 | 13% | 1.06 | 77% |
| ERC | 0.44 | 0.44 | 0.44 | 0% | 0.31 | 4% |
| HRP | 0.43 | 0.43 | 0.44 | 0% | 0.40 | 7% |
| sample mean-variance | 0.43 | 0.38 | 0.48 | 32% | 1.42 | 83% |

**10-year window, bonds and currencies:**

| method | mean Sharpe | 10th pct | 90th pct | beats 1/N | CE loss, % a year | turnover |
|---|---|---|---|---|---|---|
| 1/N | 0.24 | 0.24 | 0.24 | 0% | 1.40 | 0% |
| inverse vol | 0.32 | 0.31 | 0.33 | 100% | 1.36 | 3% |
| min variance (sample) | 0.42 | 0.39 | 0.45 | 100% | 1.69 | 2% |
| min variance (Ledoit-Wolf) | 0.40 | 0.35 | 0.45 | 100% | 1.56 | 8% |
| min variance (OAS) | 0.40 | 0.35 | 0.45 | 100% | 1.55 | 8% |
| shrunk mean-variance | 0.36 | 0.25 | 0.47 | 92% | 0.84 | 80% |
| ERC | 0.32 | 0.30 | 0.33 | 100% | 1.37 | 4% |
| HRP | 0.40 | 0.39 | 0.41 | 100% | 1.59 | 6% |
| sample mean-variance | 0.33 | 0.21 | 0.44 | 82% | 0.97 | 81% |

- **Similar assets (the DeMiguel et al. setting).** 1/N has a true Sharpe of 0.45 against 0.52 for the true optimum. With a 10-year window the best other method is ERC at 0.44. Sample mean-variance needs 50 years of data before it beats 1/N on average and stays ahead; shrunk mean-variance needs 250 years.
- **Bonds and currencies.** Volatilities differ 13-fold, so 1/N (capital weights) is far from optimal: 0.24 against 0.58. With a 10-year window min variance (sample) does best at 0.42, and every risk-based method beats 1/N in every simulated window. Here 1/N is a weak benchmark, not a hard one: sample mean-variance beats it on average from a window of 5 years.
- **Instability.** Re-estimating on a fresh 10-year window moves 81% of the sample mean-variance portfolio (one-way turnover) and 80% of the shrunk one, against 2% for sample minimum variance and 6% for HRP. Sample mean-variance and sample minimum variance share the covariance estimate, so the gap comes from the estimated means.
- **Short selling.** Without the long-only constraint, sample mean-variance from a 10-year window on bonds and currencies has a mean true Sharpe of 0.45 (long only: 0.33; the true unconstrained optimum is 0.87). But it runs a gross exposure of 48.7 times capital, so its certainty-equivalent loss is 19.5% a year against the long-only optimum: estimation error shows up as risk, not as a lower Sharpe ratio.
- Minimum variance holds the low-volatility assets. In the similar-asset market these have the lowest Sharpe ratios by construction, which is why it scores 0.33 there.

Optimiser failures across the whole grid: 0.

<!-- PILLAR10-SECTION:END -->

<!-- PILLAR11-SECTION:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

### Step 11.4: real data (pre-registered)

Plan: [pre-registration](docs/projects/pillar-11/PREREGISTRATION.md), tagged
`pillar11-preregistration` before any real-data statistic. Regenerate with
`uv run qrf study pillar11-real`. Data through 2026-12-04 (FX fixings) and 2026-12-09 (Treasury yields); the results reproduce
with your own free FRED key and will move as new data arrives. Run from commit
`e250bd5`.

Nine models forecast each series out of sample (expanding window, refit every 21 days, first
1,000 days for training). Confirmatory tests use QLIKE on 1-day forecasts.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar11/figures/real_qlike_vs_garch-dark.png"><img src="reports/pillar11/figures/real_qlike_vs_garch.png" alt="mean QLIKE of each model relative to GARCH-N by series" width="100%"></picture>

**H1: is GARCH(1,1) among the best?**

| series | scored from | origins | lowest QLIKE | models in MCS | GARCH-N in MCS |
|---|---|---|---|---|---|
| EUR | 2002-12-24 | 5,980 | EGARCH-N | 7 | yes |
| GBP | 1977-03-15 | 12,453 | GARCH-N | 8 | yes |
| AUD | 1987-12-08 | 9,763 | EGARCH-t | 7 | yes |
| NZD | 1989-02-28 | 9,457 | EGARCH-N | 4 | yes |
| JPY | 1977-03-15 | 12,453 | HAR | 5 | yes |
| CHF | 1977-03-15 | 12,453 | EGARCH-t | 5 | yes |
| CAD | 1977-03-15 | 12,453 | EGARCH-t | 1 | no |
| NOK | 1996-12-02 | 7,504 | GARCH-t | 6 | yes |
| SEK | 1996-11-08 | 7,518 | GJR-N | 6 | yes |
| UST2Y | 1980-06-06 | 11,605 | EGARCH-N | 3 | no |
| UST3Y | 1966-01-06 | 15,197 | EGARCH-t | 2 | no |
| UST5Y | 1966-01-06 | 15,197 | EGARCH-N | 2 | no |
| UST7Y | 1973-07-05 | 13,327 | GJR-t | 6 | yes |
| UST10Y | 1966-01-06 | 15,197 | EGARCH-t | 3 | no |
| UST20Y | 1997-09-30 | 7,279 | GARCH-N | 7 | yes |
| UST30Y | 1981-02-25 | 10,412 | GARCH-N | 6 | yes |

**H2: who beats GARCH-N?** Diebold-Mariano, Holm across all 128 comparisons:

| model (of 16 series, QLIKE, 1 day) | beats GARCH-N (Holm 5%) | loses to GARCH-N (Holm 5%) | lower mean loss than GARCH-N |
|---|---|---|---|
| GARCH-t | 0 | 3 | 7 |
| GJR-N | 1 | 0 | 6 |
| GJR-t | 1 | 2 | 5 |
| EGARCH-N | 5 | 0 | 9 |
| EGARCH-t | 5 | 1 | 9 |
| HAR | 2 | 5 | 4 |
| EWMA | 4 | 2 | 6 |
| Roll21 | 0 | 11 | 1 |

- **H1:** GARCH-N is in the 90% Model Confidence Set for 11 of 16 series (8 of 9 currencies, 3 of 7 Treasuries). The model with the lowest mean QLIKE is most often EGARCH-t (5 series).
- **H2:** 18 of the 128 model and series comparisons with GARCH-N (8 models times 16 series) beat it after Holm and 24 lose to it. With MSE (secondary): 0 beat it and 0 lose.
- **H3:** GJR-t beats GARCH-t after Holm in 0 of 16 series and loses in 0; its mean QLIKE is lower in 8.

**H4 and H5: vol targeting** with GARCH-t, daily rebalancing, 1x costs (FX 1 bp;
Treasuries 0.25 bp of yield times duration):

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar11/figures/real_vol_targeting-dark.png"><img src="reports/pillar11/figures/real_vol_targeting.png" alt="Sharpe ratio and volatility of volatility, buy and hold against targeted" width="100%"></picture>

| series | Sharpe, buy and hold | Sharpe, targeted | difference [95% CI] | Holm p | vol of vol | worst 1% day (10% vol) | avg leverage | days at cap |
|---|---|---|---|---|---|---|---|---|
| EUR | -0.01 | -0.12 | -0.11 [-0.23, +0.01] | 0.68 | 0.35 to 0.13 | -1.65% to -1.56% | 1.29 | 0.0% |
| GBP | -0.00 | -0.00 | -0.00 [-0.14, +0.13] | 1.00 | 0.37 to 0.09 | -1.59% to -1.59% | 0.91 | 0.0% |
| AUD | 0.16 | 0.10 | -0.06 [-0.17, +0.05] | 1.00 | 0.44 to 0.13 | -1.67% to -1.62% | 1.29 | 0.0% |
| NZD | 0.23 | 0.21 | -0.03 [-0.14, +0.08] | 1.00 | 0.40 to 0.12 | -1.74% to -1.71% | 1.61 | 0.0% |
| JPY | -0.06 | -0.14 | -0.08 [-0.19, +0.02] | 1.00 | 0.32 to 0.12 | -1.59% to -1.53% | 0.68 | 0.0% |
| CHF | -0.04 | -0.05 | -0.01 [-0.11, +0.08] | 1.00 | 0.36 to 0.19 | -1.56% to -1.49% | 1.10 | 0.0% |
| CAD | 0.03 | -0.12 | -0.16 [-0.30, -0.02] | 0.35 | 0.51 to 0.09 | -1.71% to -1.61% | 0.62 | 0.0% |
| NOK | 0.00 | -0.10 | -0.11 [-0.22, -0.00] | 0.56 | 0.34 to 0.12 | -1.69% to -1.63% | 0.83 | 0.0% |
| SEK | -0.12 | -0.21 | -0.09 [-0.19, +0.01] | 0.67 | 0.34 to 0.11 | -1.64% to -1.56% | 1.01 | 0.0% |
| UST2Y | 0.21 | 0.16 | -0.05 [-0.19, +0.09] | 1.00 | 0.62 to 0.22 | -1.75% to -1.66% | 1.72 | 0.0% |
| UST3Y | 0.12 | -0.17 | -0.29 [-0.45, -0.13] | 0.01 | 0.53 to 0.18 | -1.75% to -1.72% | 0.34 | 0.0% |
| UST5Y | 0.14 | -0.09 | -0.23 [-0.37, -0.09] | 0.03 | 0.45 to 0.13 | -1.71% to -1.69% | 0.30 | 0.0% |
| UST7Y | 0.19 | 0.11 | -0.08 [-0.21, +0.03] | 1.00 | 0.41 to 0.11 | -1.70% to -1.63% | 0.78 | 0.0% |
| UST10Y | 0.14 | -0.12 | -0.26 [-0.40, -0.12] | 0.01 | 0.42 to 0.09 | -1.67% to -1.68% | 0.29 | 0.0% |
| UST20Y | 0.22 | 0.25 | +0.03 [-0.06, +0.12] | 1.00 | 0.32 to 0.12 | -1.61% to -1.61% | 0.89 | 0.0% |
| UST30Y | 0.28 | 0.36 | +0.08 [-0.03, +0.19] | 1.00 | 0.37 to 0.12 | -1.57% to -1.59% | 0.99 | 0.0% |

- **H4:** targeting with GARCH-t changes the Sharpe ratio significantly after Holm in 3 of 16 series, and all 3 are falls (UST3Y, UST5Y, UST10Y). The difference is positive in 2, none of them significant. Median Sharpe -0.07 targeted against 0.13 buy and hold.
- **H5:** volatility of volatility falls in 16 of 16 series (95% interval below zero in 16); the worst 1% day at matched volatility is milder in 14 (interval above zero in 4).
- **Costs:** median targeted Sharpe at 0x, 1x, 2x and 3x costs: -0.04, -0.07, -0.08, -0.09. Average daily turnover 2.5% of notional (median).

**Exploratory** (reported, never called confirmatory):

- 22-day QLIKE on non-overlapping blocks: 15 of 128 comparisons beat GARCH-N at an uncorrected 5%.
- Mincer-Zarnowitz: share of model and series pairs where (a, b) = (0, 1) is not rejected at 5%: 1 day 35%, 5 days 32%, 22 days 21%.
- Ten-year rolling estimation gives GARCH-N a lower 1-day QLIKE than the expanding window in 10 of 16 series.
- Median rank of GARCH-N among the nine models by 1-day QLIKE: before 2008 4, 2008 on 3.
- Across the nine models, lower 1-day QLIKE goes with a higher net Sharpe (Spearman) at a median of +0.52 over the 16 series.
- Harvey et al. design (EWMA, 20-day half-life, daily): median Sharpe change against buy and hold -0.08, positive in 3 of 16.

**Sensitivity: failed refits** (pre-registration deviation of 2026-12-13). Expanding-window
GARCH-t and GJR-t fits on GBP and JPY stop on the stationarity bound (integrated GARCH) in
over a third of refits, which the registered rule counts as failures and replaces with the
previous parameters. Accepting those boundary fits instead (exploratory):

| count (of 16 series, or 128 comparisons for H2) | as registered | boundary fits accepted |
|---|---|---|
| H1: series with GARCH-N in the MCS | 11 | 11 |
| H2: comparisons beating GARCH-N (Holm) | 18 | 18 |
| H2: comparisons losing to GARCH-N (Holm) | 24 | 24 |
| H3: series where GJR-t beats GARCH-t (Holm) | 0 | 0 |
| H3: series where GJR-t loses to GARCH-t (Holm) | 0 | 0 |
| H4: series with a significant Sharpe change (Holm) | 3 | 3 |
| H4: series with a higher targeted Sharpe | 2 | 2 |
| H5: series where volatility of volatility falls | 16 | 16 |
| H5: series with a milder worst 1% day | 14 | 14 |

No count changes. With boundary fits accepted, the highest remaining failure share is
0.1% (GJR-N on UST3Y).

Deviation triggers that occurred (listed in the pre-registration's Deviations section): GARCH-t on GBP (expanding window): 224 of 595 refits failed; GJR-t on GBP (expanding window): 252 of 595 refits failed; GARCH-t on JPY (expanding window): 215 of 595 refits failed; GJR-t on JPY (expanding window): 234 of 595 refits failed; GJR-t on UST10Y (expanding window): 57 of 725 refits failed; GARCH-t on UST30Y (expanding window): 31 of 546 refits failed; GJR-t on UST30Y (expanding window): 46 of 546 refits failed; EGARCH-N on UST2Y: 9.2% of days at the 4x cap; EGARCH-t on UST2Y: 9.0% of days at the 4x cap; EWMA on UST2Y: 11.9% of days at the 4x cap; Roll21 on UST2Y: 13.6% of days at the 4x cap; EWMA-20d (Harvey) on UST2Y: 11.1% of days at the 4x cap.


### Step 11.2: judging forecasts against a noisy target (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar11`. Every number
below is computed by that command. The true variance is never observed, so forecasts are
scored against the sum of squared returns over the horizon. Patton (2011): only some losses
rank forecasts the same way against this noisy proxy as against the truth.

$$\text{QLIKE}(f, y) = \frac{y}{f} + \ln f, \qquad \text{MSE}(f, y) = (y - f)^2$$

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar11/figures/loss_optimal_scale-dark.png"><img src="reports/pillar11/figures/loss_optimal_scale.png" alt="loss-minimising multiple of the true variance by loss and horizon" width="100%"></picture>

**Multiple of the true variance that minimises each loss** (closed form: normal returns,
constant variance; simulated: 200,000 days of GARCH-t returns with 6 degrees of freedom):

| loss | closed form, 1d | GARCH-t, 1d | closed form, 5d | GARCH-t, 5d | closed form, 22d | GARCH-t, 22d |
|---|---|---|---|---|---|---|
| MSE | 1.00 | 0.95 | 1.00 | 0.95 | 1.00 | 0.97 |
| QLIKE | 1.00 | 1.00 | 1.00 | 1.01 | 1.00 | 1.01 |
| MAE | 0.45 | 0.34 | 0.87 | 0.68 | 0.97 | 0.76 |
| MSE-log | 0.28 | 0.22 | 0.81 | 0.68 | 0.95 | 0.81 |
| MSE-SD | 0.64 | 0.56 | 0.91 | 0.82 | 0.98 | 0.88 |

**Which forecast ranks first** in 200 simulated GJR-t markets (four years to fit, ten
years out of sample, refit yearly). 1-day target:

| forecast | MSE | QLIKE | MAE (not robust) | MSE-log (not robust) | MSE-SD (not robust) |
|---|---|---|---|---|---|
| Oracle | 65% | 90% | 0% | 0% | 0% |
| Oracle x 0.5 | 0% | 0% | 100% | 100% | 100% |
| GARCH-t | 9% | 1% | 0% | 0% | 0% |
| GJR-t | 24% | 8% | 0% | 0% | 0% |
| EWMA | 2% | 0% | 0% | 0% | 0% |
| Roll21 | 1% | 0% | 0% | 0% | 0% |

22-day target:

| forecast | MSE | QLIKE | MAE (not robust) | MSE-log (not robust) | MSE-SD (not robust) |
|---|---|---|---|---|---|
| Oracle | 62% | 84% | 50% | 62% | 66% |
| Oracle x 0.5 | 0% | 0% | 2% | 0% | 0% |
| GARCH-t | 16% | 6% | 16% | 8% | 10% |
| GJR-t | 22% | 10% | 32% | 28% | 24% |
| EWMA | 0% | 0% | 0% | 0% | 0% |
| Roll21 | 0% | 0% | 0% | 0% | 0% |

**Tests** (robust losses only; Diebold-Mariano at 5%, Model Confidence Set at 90%):

| share of markets | MSE, 1d | QLIKE, 1d | MSE, 22d | QLIKE, 22d |
|---|---|---|---|---|
| DM: GJR-t significantly better | 13% | 33% | 8% | 18% |
| DM: GARCH-t significantly better | 0% | 0% | 0% | 0% |
| MCS keeps Oracle | 98% | 100% | 98% | 100% |
| MCS keeps Oracle x 0.5 | 20% | 0% | 18% | 0% |
| MCS keeps GARCH-t | 83% | 44% | 84% | 65% |
| MCS keeps GJR-t | 94% | 74% | 89% | 79% |
| MCS keeps EWMA | 62% | 10% | 42% | 7% |
| MCS keeps Roll21 | 46% | 1% | 36% | 0% |

- QLIKE rewards 1.00 to 1.01 times the true variance on GARCH-t returns at every horizon. MSE gives 0.95 to 0.97: robust in expectation, but fat tails make its sample minimum noisy.
- MAE against one day of squared returns rewards 0.45 times the truth with normal returns and 0.34 with GARCH-t returns. Fat tails push every non-robust loss further from the truth than the closed form says.
- Ranking: with a 1-day target, MAE ranks half the true variance first in 100% of markets and QLIKE in 0%. QLIKE ranks the oracle first in 90% at 1 day and 84% at 22 days.
- Power: in a market that really is GJR, a QLIKE Diebold-Mariano test finds GJR-t significantly better than GARCH-t in 33% of ten-year samples at 1 day and 18% at 22 days. The MCS keeps GARCH-t in 44% of them at 1 day.
- Size: when two forecasts are equally good, DM rejects at 5% in 3.9% of samples with 1-day losses and 11.4% with overlapping 22-day losses. 22-day DM p-values are too small and are read with that in mind.

<!-- PILLAR11-SECTION:END -->

<!-- PILLAR12-SECTION:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

### Step 12.2: scoring forecasts with known answers (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar12`. Every number
below is computed by that command. No real forecast is scored yet: the ledger (step 12.1,
[design](docs/design/forecast-ledger.md)) starts empty and fills from the coordinator's weekly
logging command.

Yes/no calls are scored with the Brier score, split by CORP (Dimitriadis, Gneiting and Jordan
2021) into miscalibration, discrimination and uncertainty, where $\hat p$ is the isotonic
(PAV) recalibration of $p$ and $\bar y$ the event rate:

$$\bar S(p) = \underbrace{\bar S(p) - \bar S(\hat p)}_{\text{MCB}} - \underbrace{\big(\bar S(\bar y) - \bar S(\hat p)\big)}_{\text{DSC}} + \underbrace{\bar S(\bar y)}_{\text{UNC}}$$

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar12/figures/corp_reliability-dark.png"><img src="reports/pillar12/figures/corp_reliability.png" alt="CORP reliability diagram for four simulated forecasters" width="100%"></picture>

**1,000 simulated calls** (true probabilities from Beta(2, 2); the calibration test redraws
outcomes from the forecasts 499 times):

| forecaster | Brier | MCB | DSC | UNC | log score | calibration test p |
|---|---|---|---|---|---|---|
| calibrated | 0.1874 | 0.0068 | 0.0693 | 0.2500 | 0.5533 | 0.088 |
| overconfident | 0.1934 | 0.0128 | 0.0693 | 0.2500 | 0.5844 | 0.002 |
| underconfident | 0.2015 | 0.0208 | 0.0693 | 0.2500 | 0.5908 | 0.002 |
| biased up | 0.2083 | 0.0277 | 0.0693 | 0.2500 | 0.6039 | 0.002 |
| climatology | 0.2500 | 0.0000 | 0.0000 | 0.2500 | 0.6931 | 0.792 |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar12/figures/calibration_power-dark.png"><img src="reports/pillar12/figures/calibration_power.png" alt="share of samples flagged as miscalibrated by number of calls" width="100%"></picture>

**Share flagged as miscalibrated at 5%** (400 samples per cell, 99 redraws each):

| forecaster | 26 calls | 52 calls | 104 calls | 208 calls | 520 calls |
|---|---|---|---|---|---|
| calibrated | 4% | 3% | 2% | 3% | 4% |
| overconfident | 27% | 37% | 56% | 86% | 100% |
| underconfident | 13% | 20% | 39% | 68% | 98% |
| biased up | 31% | 53% | 77% | 98% | 100% |
| climatology | 2% | 2% | 3% | 2% | 3% |

Density forecasts of daily returns are judged by the probability integral transform
$u_t = F_t(y_t)$, uniform and independent when $F_t$ is right, and the Berkowitz (2001)
likelihood-ratio test on $\Phi^{-1}(u_t)$. The market is GARCH(1,1) with 0.6% daily
volatility.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar12/figures/pit_histograms-dark.png"><img src="reports/pillar12/figures/pit_histograms.png" alt="PIT histograms for four density forecasts" width="100%"></picture>

**Ten simulated years (2,500 days):**

| forecast | log score | Berkowitz LR | Berkowitz p | PIT sd of z |
|---|---|---|---|---|
| true GARCH variance | -3.7035 | 1.9 | 0.59 | 1.004 |
| too narrow (sd x 0.8) | -3.6428 | 305.7 | 5.8e-66 | 1.255 |
| too wide (sd x 1.25) | -3.6620 | 209.0 | 4.8e-45 | 0.803 |
| constant variance | -3.5882 | 54.2 | 1e-11 | 1.103 |

**Berkowitz rejection rate at 5%** (400 samples per cell):

| forecast | 250 days | 500 days | 1000 days | 2500 days |
|---|---|---|---|---|
| true GARCH variance | 6% | 5% | 4% | 5% |
| too narrow (sd x 0.8) | 99% | 100% | 100% | 100% |
| too wide (sd x 1.25) | 100% | 100% | 100% | 100% |
| constant variance | 50% | 58% | 59% | 59% |

**VaR and ES at 2.5%**, pinball loss for VaR and FZ0 (Patton, Ziegel and Chen 2019) for both:

$$\text{FZ0}(v, e; y) = -\frac{\mathbf 1[y \le v](v - y)}{\alpha e} + \frac{v}{e} + \ln(-e) - 1$$

| forecast | pinball vs truth | FZ0 minus truth | truth has lower FZ0 (4-year samples) |
|---|---|---|---|
| true GARCH variance | 1.000 | 0.0000 | reference |
| too narrow (sd x 0.8) | 1.099 | 0.1505 | 100% |
| too wide (sd x 1.25) | 1.086 | 0.0922 | 100% |
| constant variance | 1.082 | 0.0997 | 97% |

- Lowest Brier score: calibrated; highest: climatology. The identity Brier = MCB - DSC + UNC holds in every row (largest gap below 1e-12). Climatology has MCB 0.0000 and DSC 0.0000: calibrated, but it cannot tell events apart.
- On 1,000 calls the calibrated caller's MCB is 0.0068, above zero because the isotonic fit also follows noise. The resampling test allows for that (p = 0.09).
- With one year of weekly calls (52) the test flags an overconfident caller in 37% of samples and an underconfident one in 20%; with four years (208), 86% for overconfidence. Calibrated callers are flagged in 2% to 4% of samples, at or below the 5% size.
- Berkowitz rejects the true GARCH density in 4% to 6% of samples (size) and a density that is 20% too narrow in 99% of one-year samples. A constant-variance forecast is caught in only 50% of one-year samples and 59% of ten-year ones. The test looks only at the mean, variance and first-order autocorrelation of the transformed PIT, not at volatility clustering.
- Lowest log score: true GARCH variance. For the 2.5% tail, FZ0 prefers the true VaR and ES in 97% of four-year samples against the constant-variance forecast and 100% against the too-narrow one.

<!-- PILLAR12-SECTION:END -->

<!-- PILLAR13-SECTION:START -->
<!-- Generated by `qrf study`. Do not edit by hand. -->

### Step 13.5: real data (pre-registered)

Plan: [pre-registration](docs/projects/pillar-13/PREREGISTRATION.md), tagged
`pillar13-preregistration` before any real-data statistic. Regenerate with
`uv run qrf study pillar13-real`. Data through 2026-12-04 (FX fixings) and 2026-12-09 (Treasury yields); the results reproduce with your
own free FRED key and will move as new data arrives. Run from commit
`64c995b`. The forward holdout (returns from
2027-12-01) is frozen and opens once, not before 2029-12-01.

Two-state model refitted every 21 days on an expanding window from the first 1,000 returns;
rules use next-day filtered probabilities only. One Holm family of 32 tests (16 series, H1 and
H2), paired stationary bootstrap of the Sharpe difference at 1x costs.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar13/figures/real_h1_h2-dark.png"><img src="reports/pillar13/figures/real_h1_h2.png" alt="Sharpe differences of the regime rules against their baselines by series" width="100%"></picture>

| series | H1 diff [95% CI] | H1 Holm p | H2 diff [95% CI] | H2 Holm p |
|---|---|---|---|---|
| EUR | +0.04 [-0.05, +0.13] | 1.00 | -0.36 [-0.69, -0.03] | 1.00 |
| GBP | +0.00 [-0.08, +0.08] | 1.00 | -0.15 [-0.39, +0.08] | 1.00 |
| AUD | -0.01 [-0.08, +0.05] | 1.00 | +0.10 [-0.17, +0.40] | 1.00 |
| NZD | +0.04 [-0.04, +0.10] | 1.00 | -0.04 [-0.29, +0.20] | 1.00 |
| JPY | +0.03 [-0.06, +0.13] | 1.00 | -0.20 [-0.51, +0.11] | 1.00 |
| CHF | -0.04 [-0.10, +0.01] | 1.00 | -0.00 [-0.18, +0.17] | 1.00 |
| CAD | +0.03 [-0.04, +0.11] | 1.00 | -0.00 [-0.26, +0.24] | 1.00 |
| NOK | +0.05 [-0.02, +0.14] | 1.00 | +0.15 [-0.18, +0.48] | 1.00 |
| SEK | +0.03 [-0.02, +0.08] | 1.00 | +0.04 [-0.23, +0.34] | 1.00 |
| UST2Y | -0.01 [-0.07, +0.05] | 1.00 | +0.10 [-0.16, +0.34] | 1.00 |
| UST3Y | +0.06 [-0.04, +0.15] | 1.00 | -0.00 [-0.22, +0.22] | 1.00 |
| UST5Y | +0.04 [-0.05, +0.13] | 1.00 | +0.13 [-0.09, +0.35] | 1.00 |
| UST7Y | +0.01 [-0.04, +0.08] | 1.00 | -0.02 [-0.24, +0.21] | 1.00 |
| UST10Y | +0.12 [-0.01, +0.25] | 1.00 | not computable | 1.00 |
| UST20Y | -0.00 [-0.05, +0.04] | 1.00 | -0.11 [-0.41, +0.18] | 1.00 |
| UST30Y | -0.02 [-0.08, +0.05] | 1.00 | -0.15 [-0.41, +0.12] | 1.00 |

**Net Sharpe ratio by rule** (1x costs):

| series | buy and hold | regime targeting | GARCH-t targeting | EWMA targeting | binary regime | binary threshold |
|---|---|---|---|---|---|---|
| EUR | -0.01 | -0.08 | -0.12 | -0.11 | -0.38 | -0.02 |
| GBP | -0.00 | -0.00 | -0.00 | -0.01 | -0.07 | 0.09 |
| AUD | 0.16 | 0.09 | 0.10 | 0.09 | 0.10 | 0.00 |
| NZD | 0.23 | 0.24 | 0.21 | 0.23 | 0.17 | 0.21 |
| JPY | -0.06 | -0.11 | -0.14 | -0.13 | -0.38 | -0.18 |
| CHF | -0.04 | -0.09 | -0.05 | -0.04 | -0.11 | -0.11 |
| CAD | 0.03 | -0.09 | -0.12 | -0.14 | -0.42 | -0.42 |
| NOK | 0.00 | -0.05 | -0.10 | -0.12 | -0.09 | -0.24 |
| SEK | -0.12 | -0.18 | -0.21 | -0.22 | -0.21 | -0.26 |
| UST2Y | 0.21 | 0.15 | 0.16 | 0.15 | 0.15 | 0.06 |
| UST3Y | 0.12 | -0.11 | -0.17 | -0.12 | -0.06 | -0.05 |
| UST5Y | 0.14 | -0.05 | -0.09 | -0.05 | 0.07 | -0.06 |
| UST7Y | 0.19 | 0.12 | 0.11 | 0.11 | 0.16 | 0.18 |
| UST10Y | 0.14 | 0.00 | -0.12 | -0.06 | n/a | -0.00 |
| UST20Y | 0.22 | 0.25 | 0.25 | 0.26 | 0.23 | 0.34 |
| UST30Y | 0.28 | 0.34 | 0.36 | 0.35 | 0.35 | 0.50 |

**Risk and trading** (medians over the 16 series, 1x costs):

| rule (median over 16 series) | ann. vol | vol of vol | skew | max drawdown (10% vol) | worst 1% day (10% vol) | daily turnover | avg leverage | days at cap | days invested |
|---|---|---|---|---|---|---|---|---|---|
| buy and hold | 9.8% | 0.38 | +0.17 | 51% | -1.67% | 0.0% | 1.00 | 0.0% | 100% |
| regime targeting | 8.1% | 0.24 | -0.05 | 53% | -1.66% | 4.9% | 0.86 | 0.0% | 100% |
| GARCH-t targeting | 8.1% | 0.12 | -0.10 | 60% | -1.61% | 2.5% | 0.90 | 0.0% | 100% |
| EWMA targeting | 8.2% | 0.11 | -0.10 | 61% | -1.61% | 2.8% | 0.92 | 0.0% | 100% |
| binary regime | 6.0% | 0.37 | -0.09 | 60% | -1.86% | 8.7% | 0.64 | 0.0% | 64% |
| binary threshold | 5.6% | 0.71 | -0.05 | 65% | -2.01% | 3.8% | 0.45 | 0.0% | 45% |

**Costs:**

| rule (median Sharpe over 16 series) | 0x | 1x | 2x | 3x |
|---|---|---|---|---|
| buy and hold | 0.13 | 0.13 | 0.13 | 0.13 |
| regime targeting | 0.01 | -0.03 | -0.04 | -0.06 |
| GARCH-t targeting | -0.04 | -0.07 | -0.08 | -0.09 |
| EWMA targeting | -0.03 | -0.04 | -0.06 | -0.07 |
| binary regime | 0.05 | -0.06 | -0.10 | -0.14 |
| binary threshold | 0.00 | -0.01 | -0.05 | -0.08 |

**Exploratory** (never confirmatory; counts use uncorrected p-values):

| comparison | series | median difference | positive | p < 0.05 (uncorrected), up | p < 0.05 (uncorrected), down |
|---|---|---|---|---|---|
| three states: regime targeting minus GARCH-t targeting | 16 | +0.00 | 10 | 0 | 0 |
| three states: binary regime minus binary threshold | 16 | +0.00 | 8 | 0 | 0 |
| regime targeting minus EWMA targeting | 16 | +0.01 | 10 | 0 | 0 |
| H1 before 2008 | 16 | +0.00 | 10 | 1 | 0 |
| H1 2008 on | 16 | +0.03 | 13 | 1 | 0 |
| H2 before 2008 | 14 | -0.09 | 5 | 0 | 0 |
| H2 2008 on | 15 | -0.03 | 6 | 0 | 0 |
| H1 at 0x costs | 16 | +0.04 | 14 | 0 | 0 |
| H1 at 2x costs | 16 | +0.02 | 9 | 1 | 0 |
| H1 at 3x costs | 16 | +0.01 | 9 | 1 | 1 |
| H2 at 0x costs | 15 | +0.01 | 9 | 1 | 1 |
| H2 at 2x costs | 15 | -0.05 | 5 | 0 | 1 |
| H2 at 3x costs | 15 | -0.07 | 4 | 0 | 1 |

- **Power:** the plan expected a null result. In simulation the gain of regime targeting over GARCH-t targeting was a few hundredths of a Sharpe ratio, which a per-series bootstrap usually cannot detect, so a non-significant result here means "not shown", not "no effect".
- **Not computable:** 7 comparisons (1 of them H1 or H2 on the whole period, each counted as p = 1 in the Holm family), because a rule was out of the market on every day of the window.
- **H1** (regime targeting against GARCH-t targeting): significant after Holm on 0 of 16 series (0 better, 0 worse). The difference is positive on 11 of 16 computable series; median +0.03 Sharpe; smallest Holm p 1.00.
- **H2** (binary regime against binary threshold): significant after Holm on 0 of 16 series (0 better, 0 worse). Positive on 5 of 15 computable series; median -0.00; smallest Holm p 1.00. The smallest uncorrected p-value of the 32 tests is 0.040.
- **Costs:** median net Sharpe of regime targeting at 0x, 1x, 2x and 3x costs: 0.01, -0.03, -0.04, -0.06; of GARCH-t targeting: -0.04, -0.07, -0.08, -0.09.
- **Three states** (exploratory): the H1 difference is positive on 10 of 16 series and the H2 difference on 8 of 16.
- **Regimes:** the full-sample two-state fits put the turbulent state's volatility at a median 2.2 times the calm state's.
- **Refits:** the regime model's highest failed-refit rate is 3.2% (3-state, UST20Y), so the plan's 5% trigger is not reached. Warm refits stopped by the 50-iteration cap before converging: 4% (2-state), 11% (3-state).
- **GARCH-t baseline failures** are the same as in Pillar 11's registered run, series by series (477 failed refits in total).

Checks that tripped (listed in the pre-registration's Deviations section): GARCH-t on GBP: 224 of 595 refits failed; GARCH-t on JPY: 215 of 595 refits failed; GARCH-t on UST30Y: 31 of 546 refits failed; EWMA targeting (2 states) on UST2Y: 11.9% of days at the 4x cap.

**Comparisons recorded as not computable** (see the pre-registration's Deviations section):

| series | test | part | states | reason |
|---|---|---|---|---|
| EUR | H2 | before 2008 | 2 | binary regime returns have no variance |
| UST10Y | H2 | all | 2 | binary regime returns have no variance |
| UST10Y | H2 | before 2008 | 2 | binary regime returns have no variance |
| UST10Y | H2 | 2008 on | 2 | binary regime returns have no variance |
| UST10Y | H2 | costs 0x | 2 | binary regime returns have no variance |
| UST10Y | H2 | costs 2x | 2 | binary regime returns have no variance |
| UST10Y | H2 | costs 3x | 2 | binary regime returns have no variance |

**Change points and regimes, description only:**

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar13/figures/real_regime_map-dark.png"><img src="reports/pillar13/figures/real_regime_map.png" alt="smoothed turbulent-state probability by series and month with PELT breaks" width="100%"></picture>

| event | dates | series covering it | with a PELT break within a month |
|---|---|---|---|
| End of Bretton Woods | 1973-03-19 | 4 | 1 |
| Volcker disinflation | 1979-10-06 to 1982-10-31 | 10 | 9 |
| 1987 crash | 1987-10-19 | 12 | 6 |
| ERM crisis | 1992-09-16 | 12 | 0 |
| LTCM and Russian default | 1998-08-17 to 1998-10-15 | 15 | 5 |
| Lehman | 2008-09-15 | 16 | 13 |
| Euro crisis | 2010-05-01 to 2012-07-26 | 16 | 15 |
| Swiss franc floor removed | 2015-01-15 | 16 | 2 |
| March 2020 | 2020-03-01 to 2020-03-31 | 16 | 16 |
| 2022 rate rise | 2022-03-16 to 2022-12-31 | 16 | 4 |

Dated next-day regime probabilities for every series are in `reports/pillar13/real/forecasts/`.
Nothing has been logged to the Pillar 12 ledger yet.


### Step 13.3: what regime models can and cannot do (simulation)

Pure simulation with fixed seeds; regenerate with `uv run qrf study pillar13`. Every number
below is computed by that command. 40 paths of 3,000 days for each market;
the two-state model is refitted on an expanding window every 21 days from day
1,000, and only filtered probabilities from those fits drive the rules
(ADR-0081). Failed refits across all paths: 0.

$$\xi_{t|t}(j) \propto \xi_{t|t-1}(j)\, \phi\!\left(\frac{r_t - \mu_j}{\sigma_j}\right)\!\Big/\sigma_j, \qquad \xi_{t+1|t} = \xi_{t|t}^\top P$$

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar13/figures/detection_lag-dark.png"><img src="reports/pillar13/figures/detection_lag.png" alt="average probability of the turbulent state around true switches" width="100%"></picture>

**How fast each probability sees a switch** (regimes market, out-of-sample days; a switch
counts when the new spell lasts 10 days or more):

| probability | accuracy | median delay, calm to turbulent (days) | median delay, turbulent to calm (days) | switches missed |
|---|---|---|---|---|
| filtered, true parameters | 94.9% | 1 | 3 | 0% |
| filtered, real time | 94.8% | 1 | 3 | 0% |
| smoothed, full sample | 97.6% | 0 | 0 | 1% |

Same, when only volatility switches (vol regimes market):

| probability | accuracy | median delay, calm to turbulent (days) | median delay, turbulent to calm (days) | switches missed |
|---|---|---|---|---|
| filtered, true parameters | 94.8% | 1 | 3 | 0% |
| filtered, real time | 94.7% | 1 | 3 | 0% |
| smoothed, full sample | 97.6% | 0 | 0 | 1% |

**Regimes found by BIC** (full-sample fits, one and two states):

| market | BIC picks two states | turbulent / calm sigma (median) | expected turbulent spell, days (median) |
|---|---|---|---|
| regimes | 100% | 2.9 | 33 |
| vol regimes | 100% | 2.9 | 33 |
| GARCH | 100% | 2.2 | 18 |
| constant | 0% | n/a | n/a |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/pillar13/figures/sharpe_differences-dark.png"><img src="reports/pillar13/figures/sharpe_differences.png" alt="Sharpe difference of regime rules against volatility rules by market" width="100%"></picture>

**Net Sharpe ratio by rule** (mean across paths, 1 bp one-way cost, weight set at the close
and earned the next day):

| rule | regimes | vol regimes | GARCH |
|---|---|---|---|
| buy and hold | 0.27 | 0.22 | 0.28 |
| regime targeting | 0.53 | 0.27 | 0.26 |
| GARCH-t targeting | 0.50 | 0.25 | 0.29 |
| EWMA targeting | 0.48 | 0.26 | 0.29 |
| binary regime | 0.68 | 0.26 | 0.21 |
| binary threshold | 0.64 | 0.25 | 0.17 |

**Regime rule minus its baseline, on the same paths:**

| comparison | mean | low | high | regime rule ahead |
|---|---|---|---|---|
| regimes: regime targeting minus GARCH-t targeting | +0.03 | +0.02 | +0.05 | 78% |
| regimes: regime targeting minus EWMA targeting | +0.04 | +0.02 | +0.07 | 65% |
| regimes: binary regime minus binary threshold | +0.04 | -0.04 | +0.12 | 52% |
| vol regimes: regime targeting minus GARCH-t targeting | +0.02 | +0.01 | +0.03 | 70% |
| vol regimes: regime targeting minus EWMA targeting | +0.01 | -0.01 | +0.03 | 55% |
| vol regimes: binary regime minus binary threshold | +0.01 | -0.05 | +0.06 | 52% |
| GARCH: regime targeting minus GARCH-t targeting | -0.02 | -0.05 | -0.00 | 32% |
| GARCH: regime targeting minus EWMA targeting | -0.03 | -0.05 | +0.00 | 32% |
| GARCH: binary regime minus binary threshold | +0.04 | -0.04 | +0.12 | 62% |

**Volatility of volatility** (scale-free; lower is steadier risk):

| rule | regimes | vol regimes | GARCH |
|---|---|---|---|
| buy and hold | 0.40 | 0.40 | 0.37 |
| regime targeting | 0.13 | 0.13 | 0.20 |
| GARCH-t targeting | 0.13 | 0.13 | 0.14 |
| EWMA targeting | 0.16 | 0.16 | 0.13 |
| binary regime | 0.20 | 0.21 | 0.22 |
| binary threshold | 0.56 | 0.53 | 0.56 |

- **Lag.** In the regimes market the real-time filtered probability needs a median 1 day to cross 0.5 after a calm-to-turbulent switch and 3 days after a turbulent-to-calm one; the smoothed probability needs 0 days and 0 days, because it sees the days after. Accuracy is 94.8% in real time against 97.6% smoothed. Real-time fits are almost as good as the true parameters (94.9%).
- **Regimes where there are none.** BIC prefers two states in 100% of the pure GARCH paths, with a turbulent state 2.2 times as volatile as the calm one. Volatility clustering looks like switching. With constant volatility BIC picks two states in 0% of paths.
- **Regimes market.** Regime targeting minus GARCH-t targeting: +0.03 Sharpe (95% interval above zero; the regime rule is ahead on 78% of paths). Minus EWMA targeting: +0.04 (95% interval above zero). Binary regime minus binary threshold: +0.04 (interval includes zero; ahead on 52% of paths).
- **Vol regimes market.** Regime targeting minus GARCH-t targeting: +0.02 Sharpe (95% interval above zero; the regime rule is ahead on 70% of paths). Minus EWMA targeting: +0.01 (interval includes zero). Binary regime minus binary threshold: +0.01 (interval includes zero; ahead on 52% of paths).
- **GARCH market.** Regime targeting minus GARCH-t targeting: -0.02 Sharpe (95% interval below zero; the regime rule is ahead on 32% of paths). Minus EWMA targeting: -0.03 (interval includes zero). Binary regime minus binary threshold: +0.04 (interval includes zero; ahead on 62% of paths).

<!-- PILLAR13-SECTION:END -->

## Run

```bash
cp .env.example .env          # add FRED_API_KEY (free)
make install
make refresh                  # fetch -> build -> check  (or: uv run qrf refresh)
make test                     # also: make lint, make typecheck
make hooks                    # optional: run the pre-commit checks on every commit
make app                      # engine lab and study explorer (Streamlit)
uv run qrf study futures      # Pillar 3 simulated futures lab (exact, seeded)
uv run qrf study positioning  # Pillar 3 pre-registered CFTC / EIA study (live data)
uv run qrf study pillar6      # Pillar 6 pair tests on simulated pairs (exact, seeded)
```

Query with SQL:

```python
import duckdb

con = duckdb.connect("data/warehouse.duckdb", read_only=True)
con.sql("SELECT date, value FROM observations WHERE series_id = 'DGS10' ORDER BY date DESC LIMIT 5")
```

## Data sources and terms

Only public data are used, and they are never committed (ADR-0002); collectors download them
into `data/`. Every series is credited to its publisher:

| Publisher (via) | Series | Terms |
|---|---|---|
| Board of Governors of the Federal Reserve System (FRED) | Treasury yields (H.15), fed funds, H.10 exchange rates | U.S. government work, public domain |
| Federal Reserve Bank of St. Louis (FRED) | 10Y-2Y spread, 10Y breakeven | Public, credited |
| U.S. Bureau of Labor Statistics (FRED) | CPI, unemployment rate | U.S. government work, public domain |
| European Central Bank (FRED) | Euro short-term rate (€STR) | Free reuse with the source quoted: Source: ECB statistics |
| Bank of England (FRED) | SONIA | Open Government Licence v3.0 (statement below) |
| OECD (FRED) | Short-term interest rates, Main Economic Indicators | CC BY 4.0: OECD (2026), Main Economic Indicators, https://www.oecd.org/en/publications/serials/main-economic-indicators_g1g11c1c.html |
| U.S. Department of the Treasury | Daily par and real yield curves | U.S. government work, public domain |
| U.S. Commodity Futures Trading Commission | Commitments of Traders (disaggregated) | Public domain; acknowledgement requested: Source: CFTC |
| U.S. Energy Information Administration | Weekly crude oil stocks and natural gas storage (EIA surveys only) | Public domain: Source: U.S. Energy Information Administration |

The Treasury total-return indices are this repository's own calculation from the H.15 yields
(ADR-0017), not a published index.

This product uses the FRED&reg; API but is not endorsed or certified by the Federal Reserve Bank
of St. Louis. Series with a third-party copyright notice on FRED are not used, nor EONIA (a
private benchmark) or SOFR (ADR-0015, ADR-0016). No oil prices are used: EIA's daily spot prices are sourced from a
data vendor (Refinitiv), and its futures prices are exchange data (ADR-0020).

SONIA data are licensed under the Open Government Licence v3.0 and copyright the Governor and
Company of the Bank of England. The trade marks "Bank of England" and "SONIA" are registered
trade marks of the Bank of England.

## Documentation

- [Pillar 0 write-up](docs/projects/pillar-0/PROJECT.md)
- [Pillar 2 write-up](docs/projects/pillar-2/PROJECT.md)
- [Pillar 5 write-up](docs/projects/pillar-5/PROJECT.md)
- [Pillar 4 write-up](docs/projects/pillar-4/PROJECT.md) and [pre-registration](docs/projects/pillar-4/PREREGISTRATION.md)
- [Pillar 6 write-up](docs/projects/pillar-6/PROJECT.md) and [pre-registration](docs/projects/pillar-6/PREREGISTRATION.md)
- [Pillar 7 write-up](docs/projects/pillar-7/PROJECT.md)
- [Pillar 9 write-up](docs/projects/pillar-9/PROJECT.md)
- [Pillar 10 write-up](docs/projects/pillar-10/PROJECT.md)
- [Pillar 13 write-up](docs/projects/pillar-13/PROJECT.md) and [pre-registration](docs/projects/pillar-7/PREREGISTRATION.md)
- [Pillar 11 write-up](docs/projects/pillar-11/PROJECT.md) and [pre-registration](docs/projects/pillar-11/PREREGISTRATION.md)
- [Backtester design](docs/design/backtester.md)
- [Design docs](docs/design/)
- [Decision records](docs/decisions/)
- [Development log](docs/devlog/)
- [Learning notes](docs/learning/)
- [References](references.bib)

## Licence

The code is released under the [MIT licence](LICENSE); data keep their own terms, listed in [Data sources and terms](#data-sources-and-terms).
