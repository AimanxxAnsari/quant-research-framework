# Pre-registration: volatility forecasts on FX and Treasuries, and what they are worth

**Status:** draft, waiting for the owner's approval. Once approved it is tagged
`pillar11-preregistration` before any real-data statistic is computed. Any later change is a
new, dated section at the end; nothing above it is edited.

**What was looked at before writing this:** the first and last date and the number of
observations of each series below. No return, volatility or forecast of real data has been
computed. All methods were tested on simulated data only (steps 11.1 and 11.2, `qrf study
pillar11`).

**Prior use of the data:** Pillar 2 described these FX series (realised volatility, fat tails,
variance ratios), Pillar 4 ran trading rules on the currencies, and Pillar 6 ran pair tests on
the Treasury curve and FX. None of them fitted or compared volatility forecasts, but the
general facts (FX volatility clusters, bond volatility rises with maturity) were known when
this plan was written.

## 1. Questions and expected answers
1. **Does anything beat a GARCH(1,1)?** Among the nine models (ADR-0060), is the plain
   GARCH(1,1) with normal errors beaten out of sample at the 1-day horizon?
   *Expected, stated in advance:* not on FX (Hansen and Lunde 2005 found nothing beat it on
   DM/USD). Student-t errors and HAR may tie it; EWMA and the 21-day mean should lose. For
   Treasuries there is no strong prior.
2. **Does asymmetry help?** Does GJR-t beat GARCH-t? *Expected:* not on FX, where there is no
   clear "bad news" direction. Possibly on Treasuries, but with no strong prior on the sign.
3. **Is a better forecast worth anything?** Does daily volatility targeting with the forecasts
   change the Sharpe ratio, tails and stability of risk, after costs? *Expected:* little change
   in Sharpe for bonds and currencies, a smaller left tail and steadier volatility (Harvey et
   al. 2018), and daily rebalancing costs that eat part of any gain.

The simulation (step 11.2) showed low power: in a market that really is GJR, a QLIKE
Diebold-Mariano test finds GJR better in about a third of ten-year samples. A null result is
expected and will be reported as plainly as a positive one.

## 2. Data
| Series | Source | Start (first day used) | Reason for the start |
|---|---|---|---|
| GBP, JPY, CHF, CAD | FRED H.10 noon rates, USD per foreign unit (ADR-0005) | 1973-03-19 | generalised float after Bretton Woods |
| AUD | same | 1983-12-12 | float of the Australian dollar |
| NZD | same | 1985-03-04 | float of the New Zealand dollar |
| SEK | same | 1992-11-19 | krona left its ECU peg |
| NOK | same | 1992-12-10 | krone left its ECU peg |
| EUR | same | 1999-01-04 | euro launch (first day in the series) |
| UST 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y | par-bond total-return indices from constant-maturity yields (ADR-0017) | first day of each series (1962 to 1993) | none needed |

- **Returns:** daily log returns of the series as stored. No forward filling. A missing day
  makes the next return span the gap. Zero returns (unchanged fixings) are kept.
- **Data through:** the last date in the warehouse when the study is run, stated in the
  results. The results reproduce with the reader's own free FRED key and will move as new
  data arrives.
- **Vol targeting** (section 5) needs excess returns. FX: spot log return plus the foreign
  short rate minus the dollar short rate (ADR-0008). Bonds: total return minus the dollar
  short rate. Its sample per series starts at the later of the forecast start and the first
  date with both short rates (for example GBP 1997, when SONIA starts).

## 3. Forecasts
- The nine models of ADR-0060 with the conventions of ADR-0061: zero mean, decimal log
  returns, a forecast for horizon h is the expected sum of squared returns over the next h
  days.
- **Expanding window, refit every 21 trading days**, parameters frozen in between. The first
  refit uses the first 1,000 returns of each series; forecasts start at that origin.
- Horizons 1, 5 and 22 days. Target: the realised sum of squared returns over the horizon.
- **Evaluation sample per series:** every origin where all nine models have a forecast and
  the 22-day target is complete, so all horizons and models share the same dates.
- Failed refits keep the previous parameters (ADR-0061). The number of failed refits per
  model and series is reported. If more than 5% of a model's refits fail on a series, that
  is listed as a deviation.

## 4. Confirmatory tests (1-day horizon, QLIKE)
| ID | Question | Method | Decision rule |
|---|---|---|---|
| H1 | Is GARCH(1,1)-N among the best models? | Model Confidence Set per series, QLIKE, range statistic, stationary bootstrap, 90% level, 1,000 reps, seed 2026, mean block length max(1, n^(1/3)) | report the number of series (out of 16, and per asset class) where GARCH-N is in the MCS |
| H2 | Which models beat or lose to GARCH-N? | Diebold-Mariano on QLIKE, each of the other 8 models against GARCH-N, per series: 128 tests. Newey-West variance, t reference | Holm correction across all 128 at 5% family-wise error. Significant wins and losses listed |
| H3 | Does asymmetry help? | Diebold-Mariano on QLIKE, GJR-t against GARCH-t, per series: 16 tests | Holm across the 16 at 5% |

QLIKE is the main loss because it is robust to the noisy target and less driven by outliers
than MSE (Patton 2011; step 11.2). The same three tests with **MSE** are reported as a
secondary check; if they disagree with QLIKE, both are shown and QLIKE decides.

## 5. Volatility targeting (confirmatory, daily rebalancing)
- **Position:** for each series and each of the nine models, hold a long position with
  weight $w_t = \min(4, \sigma^* / \hat\sigma_{t+1})$ set at the close of day t and earned on
  day t+1. Here $\hat\sigma_{t+1} = \sqrt{252\, \hat V_{t,1}}$ is the model's annualised
  1-day forecast, and $\sigma^*$ is the annualised volatility of that series over its first
  1,000 returns (the first training sample, before any evaluation day). So the average
  leverage stays near one and each series keeps its own scale. 4 is the framework's leverage
  limit (`config/backtest.yaml`).
- **Benchmark:** buy and hold, weight 1 every day.
- **Costs:** one way on $|w_t - w_{t-1}|$ each day: FX 1 bp (ADR-0009), Treasuries 2 bp (the
  ETF rate, as a bond index has no cost of its own in the config). Swept at 0x, 1x, 2x and 3x.
  The benchmark pays nothing after its entry.
- **Measured per series and model:** net Sharpe ratio (excess returns, annualised), annualised
  volatility, volatility of volatility (standard deviation over mean of the 63-day rolling
  volatility), maximum drawdown, skewness, worst 1% daily return, average daily turnover.

| ID | Question | Method | Decision rule |
|---|---|---|---|
| H4 | Does targeting with GARCH-t change the Sharpe ratio after 1x costs? | Per series: Sharpe of the targeted position minus buy-and-hold Sharpe; stationary bootstrap of the paired daily returns, mean block 21 days, 2,000 reps, seed 2026; two-sided p-value | Holm across the 16 series at 5% |
| H5 | Does targeting make risk steadier and the left tail smaller? | Per series, GARCH-t targeted against buy and hold: volatility of volatility and worst 1% day | report the share of series where each improves, with the same bootstrap's 95% intervals; no significance claim |

GARCH-t is fixed in advance as the model for H4 and H5 (fat tails, no asymmetry, the usual
desk choice), so the result does not depend on which model wins H1 to H3. The other eight
models are reported in the same table without a test.

## 6. Exploratory (reported, never called confirmatory)
- QLIKE and MSE at 5 and 22 days. Diebold-Mariano at 22 days on **non-overlapping** 22-day
  blocks, because the overlapping version rejects about 11% of the time at a nominal 5%
  (step 11.2).
- Mincer-Zarnowitz regressions (Newey-West) for every model, series and horizon.
- Rolling 10-year estimation windows instead of expanding.
- Results split by decade, and before and after 2008.
- Rank correlation, across models, between 1-day QLIKE and net vol-targeting Sharpe: does a
  better forecast pay?
- Vol targeting with 22-day forecasts and monthly rebalancing (the Harvey et al. design), to
  see how much daily rebalancing costs.

## 7. What will be published
A README section generated from the results (no hand-typed numbers), per-series tables of
losses, test results and vol-targeting metrics, charts in light and dark, the data-through
date, and this document. Any deviation from this plan goes in a dated "Deviations" section
below, with the reason.

## Deviations
None yet.
