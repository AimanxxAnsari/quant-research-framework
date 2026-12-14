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

Float dates checked against primary sources: Reserve Bank of Australia (AUD), Reserve Bank
of New Zealand (NZD), Sveriges Riksbank (SEK), IMF (NOK, ECU peg from October 1990 to
10 December 1992), and the New York Fed's 1973 review (markets reopened on 19 March 1973
after the closure that ended Bretton Woods). Known events kept in the sample: sterling in
the ERM (1990 to 1992, pegged to the mark but floating against the dollar) and the end of
the Swiss franc's euro floor on 15 January 2015, an extreme one-day move that will dominate
MSE for CHF. Neither is removed.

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
  1-day forecast, and $\sigma^*$ is a constant per series: its annualised volatility over its
  first 1,000 returns (the first training sample, before any evaluation day). 4 is the
  framework's leverage limit (`config/backtest.yaml`).
- **Why the level of $\sigma^*$ barely matters:** Sharpe ratio, skewness and volatility of
  volatility do not change when a return series is multiplied by a constant, so $\sigma^*$
  only enters through the leverage cap. Average leverage can be well away from one (calm
  1960s bond years give a low $\sigma^*$), so the share of days at the cap is reported; above
  5% for a series, it is listed as a deviation.
- **Benchmark:** buy and hold, weight 1 every day.
- **Costs:** one way on $|w_t - w_{t-1}|$ each day. FX: 1 bp of notional (ADR-0009).
  Treasuries: bid-ask spreads are quoted in yield, so the cost is 0.25 bp of yield times the
  index's modified duration that day. For a par bond with semiannual coupons, yield $y$
  (decimal) and maturity $T$ years, that duration is $D = \big(1 - (1 + y/2)^{-2T}\big)/y$,
  which gives roughly 0.5 bp of notional for the 2Y, 2 bp for the 10Y and 4 bp for the 30Y
  at typical yields. The 0.25 bp is an assumption, not a measurement. All costs are swept at
  0x, 1x, 2x and 3x. The benchmark pays nothing after its entry.
- **Measured per series and model:** net Sharpe ratio (excess returns, annualised), annualised
  volatility, volatility of volatility (standard deviation over mean of the 63-day rolling
  volatility), skewness, average daily turnover, average leverage and share of days at the cap.
  Maximum drawdown and the worst 1% daily return depend on leverage, so they are compared
  after scaling the targeted and buy-and-hold return series to the same full-sample
  volatility. That scaling is for reporting only and never feeds a trading decision.
- **Cost drag** of daily rebalancing is read directly from the 0x to 3x sweep.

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
- A replication of the Harvey et al. (2018) design: daily rebalancing on an EWMA volatility
  with a 20-day half-life, to set our numbers beside the published ones. (Our EWMA baseline
  uses lambda 0.94, a half-life of about 11 days.)

## 7. What will be published
A README section generated from the results (no hand-typed numbers), per-series tables of
losses, test results and vol-targeting metrics, charts in light and dark, the data-through
date, and this document. Any deviation from this plan goes in a dated "Deviations" section
below, with the reason.

## Deviations

### 2026-12-13: the 30-year index between 2002 and 2006 is left out of scoring
Written after the plan was approved and tagged (`pillar11-preregistration`, commit 253151e) and
before any real-data statistic was computed. Only the dates of the series had been looked at.

**What was missed.** From 2002-02-19 to 2006-02-08 the 30-year constant-maturity yield (DGS30)
is not a market yield: no new 30-year bonds were issued, and the Treasury published the 20-year
yield plus an extrapolation factor instead. Pillar 6 found this (its pre-registration, section
2). The UST 30Y index is built from DGS30, so in that window it moves like a 20-year bond.

**Change (owner's decision).** For the UST 30Y series only:
- The models still run through the window, since its daily changes track the 20-year yield
  and keep the filters sensible.
- Origins whose target days (o+1 to o+22) touch 2002-02-19 to 2006-02-08 are dropped from
  every loss, test and Mincer-Zarnowitz regression, for all horizons, so all horizons keep
  sharing the same dates.
- Vol-targeting daily returns dated inside the window are dropped for both the targeted
  position and buy and hold.
- The number of series (16) and the Holm families in H2, H3 and H4 do not change.

**Alternatives rejected:** starting the 30Y in 2006 (loses 1977 to 2002); splitting it into
two series (changes the Holm families); keeping the window (four years of a 20-year bond
scored as a 30-year one).

### 2026-12-13: failed refits above the 5% trigger
Written after the forecasts were computed and **before any loss, test or vol-targeting result
was looked at**. Only the failed-refit counts and the fitted parameters of the failing
windows were examined.

**What happened.** Section 3 says a failed refit keeps the previous parameters and that more
than 5% failures for a model on a series is listed here. With the expanding window, these
exceed 5%:

| Series | Model | Failed refits |
|---|---|---|
| GBP | GJR-t | 252 of 595 (42%) |
| JPY | GJR-t | 234 of 595 (39%) |
| GBP | GARCH-t | 224 of 595 (38%) |
| JPY | GARCH-t | 215 of 595 (36%) |
| UST30Y | GJR-t | 46 of 546 (8%) |
| UST10Y | GJR-t | 57 of 725 (8%) |
| UST30Y | GARCH-t | 31 of 546 (6%) |

The ten-year rolling window (exploratory) stays below 5% everywhere.

**Cause.** Every failure is optimiser flag 8. On GBP and JPY the failing fits sit on the
stationarity boundary: omega near zero and alpha + beta = 1.000 (integrated GARCH, close to an
EWMA). Long samples that span regime changes push estimated persistence to one (Lamoureux and
Lastrapes 1990), and `arch` stops at its bound with flag 8. Restarting from the last good
parameters does not change the fit. Failures alternate with successes; the longest streak is
9 refits (about 9 months), so the reused parameters are never older than that and are
themselves near the boundary.

**What is done (owner's decision).**
- The confirmatory results (H1 to H5) are reported exactly as registered: a failed refit keeps
  the previous parameters.
- One exploratory sensitivity run accepts boundary fits as valid (flag 8 with persistence of
  at least 0.999) and repeats H1 to H5. The README says whether any conclusion changes.

**Rejected:** making the boundary rule the confirmatory method (it would change the plan after
the forecasts exist, even though no result had been seen).

### 2026-12-13: days at the leverage cap above 5% (reported, no change)
Section 5 says a series with more than 5% of days at the 4x leverage cap is listed here. This
happens on the UST 2Y only, and only for models outside the confirmatory tests (1x costs):
EGARCH-N 9.2%, EGARCH-t 9.0%, EWMA 11.9%, 21-day mean 13.6%, and the exploratory
Harvey-style EWMA 11.1%. GARCH-t, the model fixed for H4 and H5, is at the cap on no day of
any series. Nothing is changed; the README table reports the share of days at the cap for
every series.
