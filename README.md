# quant-research-framework

[![CI](https://github.com/AimanxxAnsari/quant-research-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/AimanxxAnsari/quant-research-framework/actions/workflows/ci.yml)

**A cross-asset quant research framework built on a point-in-time, reproducible data foundation.**

An independent quant research project covering rates, FX, equity, commodity and volatility data:
statistics, energy-futures term structure, a backtesting engine with overfitting controls,
synthetic-data validation, relative value and statistical arbitrage, systematic strategies, risk
(VaR / ES / EVT / copulas), portfolio construction and yield-curve models, volatility forecasting
and regime models. Every number is meant to be traceable to raw data, code and assumptions.

## Roadmap

| Pillar | Topic | Progress |
|---|---|---|
| 0 | Data foundation: collectors, immutable raw store, clean tables, quality checks | Built |
| 2 | Returns, volatility estimators, distributions, correlation and non-synchronous data, variance ratio, Hurst | Built; results on market data withdrawn (data terms) |
| 3 | Energy futures: contract mapping, roll engine, curves, convenience yield, Schwartz-Smith | Planned |
| 4 | Backtesting engine, costs, walk-forward, purged CV, Deflated Sharpe, PBO | Built: two engines, validation toolkit, pre-registered study, engine lab app ([design](docs/design/backtester.md)); study results withdrawn (data terms) |
| 5 | Synthetic data and known-answer tests: how often methods fool you | Built |
| 6 | Pairs, cointegration, Kalman hedge ratios, PCA statistical arbitrage | Planned |
| 7 | Trend, carry, cross-sectional momentum, FX forward-premium regression | Planned |
| 9 | Risk engine: VaR / ES, backtests, stress tests, EVT, copulas | Planned |
| 10 | Portfolio construction, factor models, yield-curve PCA, Nelson-Siegel-Svensson, short-rate models | Planned |
| 11 | Volatility clustering, GARCH family, HAR-RV, variance risk premium | Planned |
| 12 | Forecast ledger and calibration | Planned |
| 13 | Regime models: HMM, Markov switching, change points | Planned |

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
| FRED | 32 series: Treasury constant-maturity yields, fed funds, real yield, breakeven, 9 H.10 FX rates, WTI and Brent spot, CPI, unemployment, and short rates for 10 currencies (daily for USD and GBP, and EUR from October 2019; monthly OECD averages otherwise) | from 1947 (series-dependent) to the latest release |
| US Treasury | Daily par nominal (from 1990) and real (from 2003) yield curves, 19 tenors | 1990 to latest |
| Built from the above | Treasury 2, 5, 10 and 30-year par-bond total-return indices, Brent spot (ADR-0017) | from 1962 (series-dependent) |

### Public price series

<!-- PUBLIC_PRICES:START -->
[Removed from history: this included Brent, which is vendor data (ADR-0020).]
<!-- PUBLIC_PRICES:END -->

Design: [`docs/design/data-foundation.md`](docs/design/data-foundation.md).
Decisions: [`docs/decisions/`](docs/decisions/).

**Data is never committed.** Raw vendor data and derived tables stay local
([ADR-0002](docs/decisions/ADR-0002-data-licensing.md)); the repository holds code, configuration,
tests on synthetic payloads, and documentation.

## Pillar 2: statistics toolkit

Modules in `quant_research.stats`: `returns` (simple/log, CAGR, drawdowns), `volatility`
(close-to-close, EWMA, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang), `distribution`
(moments, Jarque-Bera, tail frequency), `dependence` (beta, rolling correlation, lead-lag,
non-synchronous correction), `random_walk` (Lo-MacKinlay variance ratio with robust z*, R/S Hurst
with shuffled baseline, Lo's modified R/S). Every function has a known-answer test on simulated
data. Cross-asset monitor: `uv run qrf monitor`.

## Pillar 2 results (withdrawn)

The Pillar 2 results (fat tails, volatility estimators, non-synchronous data, random-walk and
long-memory tests, cross-asset correlation) were computed on ETF prices from a vendor whose
terms do not allow publishing results, so they were withdrawn and the vendor removed (ADR-0015).
They return when the study runs on a public price source. Every estimator is still
tested on simulated data with known answers.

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

## Pillar 4: do popular trading rules survive overfitting correction?

2,364 pre-registered trials: 14 rule families (seven popular indicator strategies and the
classic academic rules) on 33 ETFs and 9 currencies, judged against buy-and-hold (ETFs) or cash
(currencies) with realistic timing and costs, then corrected for the search with SPA, StepM,
BHY haircuts, the Deflated Sharpe Ratio, PBO, walk-forward and CPCV.

The results are withdrawn: the ETF trials ran on prices from a vendor whose terms do not allow
publishing results or sharing backtests, and that vendor has been removed (ADR-0015). The
engines, the validation toolkit and the pre-registration stay; the study returns on a source
whose terms allow it, with the change recorded as a deviation from the pre-registration.

### Engine lab and study explorer

A local Streamlit app ([design](docs/design/app.md)). The **engine lab** runs any of the 14
rule families on one asset with the weights engine, the loop engine, or both. With both, each
engine's analysis sits side by side (metrics against the benchmark, growth of 1, drawdown,
position), followed by the comparison: metrics and their difference, the NAV gap over time, run
times and the look-ahead check. The **study explorer** shows the Pillar 4 results when they are
present (headline tests, trial Sharpe ratios, a filterable trial table, per-asset statistics,
the holdout); while they are withdrawn it says so.

It works from a clean clone on a seeded synthetic market (no keys), or on your own data after
`make refresh`. Anything tuned in the lab is in-sample exploration, not part of the study.

```bash
uv sync --group app
uv run qrf app        # or: make app
```

## Run

```bash
cp .env.example .env          # add FRED_API_KEY (free)
make install
make refresh                  # fetch -> build -> check  (or: uv run qrf refresh)
make test                     # also: make lint, make typecheck
make hooks                    # optional: run the pre-commit checks on every commit
make app                      # engine lab and study explorer (Streamlit)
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
| U.S. Energy Information Administration (FRED) | WTI and Brent spot prices | U.S. government work, public domain |
| U.S. Bureau of Labor Statistics (FRED) | CPI, unemployment rate | U.S. government work, public domain |
| European Central Bank (FRED) | Euro short-term rate (€STR) | Free reuse with the source quoted: Source: ECB statistics |
| Bank of England (FRED) | SONIA | Open Government Licence v3.0 (statement below) |
| OECD (FRED) | Short-term interest rates, Main Economic Indicators | CC BY 4.0: OECD (2026), Main Economic Indicators, https://www.oecd.org/en/publications/serials/main-economic-indicators_g1g11c1c.html |
| U.S. Department of the Treasury | Daily par and real yield curves | U.S. government work, public domain |

This product uses the FRED&reg; API but is not endorsed or certified by the Federal Reserve Bank
of St. Louis. Series with a third-party copyright notice on FRED are not used, nor EONIA (a
private benchmark) or SOFR (ADR-0015, ADR-0016).

SONIA data are licensed under the Open Government Licence v3.0 and copyright the Governor and
Company of the Bank of England. The trade marks "Bank of England" and "SONIA" are registered
trade marks of the Bank of England.

## Documentation

- [Pillar 0 write-up](docs/projects/pillar-0/PROJECT.md)
- [Pillar 2 write-up](docs/projects/pillar-2/PROJECT.md)
- [Pillar 5 write-up](docs/projects/pillar-5/PROJECT.md)
- [Pillar 4 write-up](docs/projects/pillar-4/PROJECT.md) and [pre-registration](docs/projects/pillar-4/PREREGISTRATION.md)
- [Backtester design](docs/design/backtester.md)
- [Design docs](docs/design/)
- [Decision records](docs/decisions/)
- [Development log](docs/devlog/)
- [Learning notes](docs/learning/)
- [References](references.bib)
