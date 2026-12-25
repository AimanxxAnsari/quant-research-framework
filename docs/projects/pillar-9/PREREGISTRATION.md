# Pre-registration: VaR and ES forecasts on FX, Treasuries and two books, and how they backtest

**Status: DRAFT. Not approved.** It needs the owner's explicit approval, given to the
coordinator. Once approved, the coordinator merges it and tags `pillar9-preregistration`, and
only then is any real-data statistic computed. Any later change is a new, dated section at the
end; nothing above it is edited. Section 9 lists the choices the owner still has to confirm.

**What was looked at before writing this:** nothing new. The series and their start dates are
the ones registered and used by Pillar 11 (its pre-registration, section 2). No return, VaR,
ES, breach, loss or stress number on real data has been computed for Pillar 9. Every method
was built and tested on simulated data only (steps 9.1 to 9.3, `qrf study pillar9`).

**Prior use of the data.** These series are not fresh, and some results on them are known:
- **Pillar 5** used `risk/var.py` (historical and EWMA VaR, Kupiec) on simulated data only;
  it computed nothing on these series.
- **Pillar 2** described the FX series: fat tails, volatility clustering, variance ratios.
- **Pillar 4** ran popular trading rules on the currencies.
- **Pillar 6** ran pair, curve PCA and copula tests on the Treasury curve and FX, including
  bivariate t copulas; its holdout A has been opened (tag `pillar6-holdout-a-opened`).
- **Pillar 7** ran carry and momentum. The trend book in this plan is Pillar 7's H4b strategy,
  whose returns are known: 8.1% a year, mostly before 2009, with the leverage cap binding at
  757 of 766 decisions, so it is mostly a bond trend strategy.
- **Pillar 11** compared volatility forecasts on all 16 series. GARCH-N was in the 90% Model
  Confidence Set for 8 of 9 currencies and 3 of 7 Treasuries; EGARCH models were best on the
  2Y, 3Y, 5Y and 10Y Treasuries. GARCH-t and GJR-t refits failed on the stationarity boundary
  for 36% to 42% of refits on GBP and JPY. Pillar 11 also found that the 30-year yield is an
  extrapolation from 2002-02-19 to 2006-02-08.

None of these computed VaR, ES or backtests, but the facts above shape the expectations in
section 1 and were known when this plan was written.

## 1. Questions and expected answers
1. **Coverage and clustering.** Which of the five methods give 99% VaR forecasts with the
   right breach rate and no clustering, on each single series and each book?
   *Expected, stated in advance:* historical simulation (HS) and EWMA normal fail most often:
   HS reacts slowly (clustered breaches), and the normal law is too thin-tailed for FX at 99%.
   GARCH-t, filtered historical simulation (FHS) and GARCH-EVT pass on most series (McNeil and
   Frey 2000; Kuester, Mittnik and Paolella 2006).
2. **Expected shortfall.** Which methods' 97.5% ES passes the Acerbi-Szekely Z2 test?
   *Expected:* the same split as question 1; EWMA normal underestimates ES on FX.
3. **Comparison.** Do the GARCH-based methods score better than historical simulation, the
   industry default, on the FZ0 loss of 97.5% VaR and ES (Nolde and Ziegel 2017)?
   *Expected:* yes on most series; differences between GARCH-t, FHS and GARCH-EVT small.

The simulation (step 9.2) measured the tests' size and power. With 2,500 days, Kupiec, Z2 and
the FZ0 test held their size; DQ with chi-square critical values rejected about 10% of correct
forecasts at a nominal 5%, and Christoffersen's independence test about 1.5%. Real samples
here run from about 5,000 to 13,000 days after the first 1,000 training returns, so power is higher than in the simulation, but the
models are also estimated, which the simulation left out. Null results are reported as plainly
as rejections.

## 2. Data
| Series | Source | Start (first day used) |
|---|---|---|
| GBP, JPY, CHF, CAD | FRED H.10 noon rates, USD per foreign unit | 1973-03-19 |
| AUD | same | 1983-12-12 |
| NZD | same | 1985-03-04 |
| SEK | same | 1992-11-19 |
| NOK | same | 1992-12-10 |
| EUR | same | 1999-01-04 |
| UST 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y | par-bond total-return indices from FRED constant-maturity yields (ADR-0017) | first day of each series |
| Curve for stress tests | FRED DGS2, DGS3, DGS5, DGS7, DGS10, DGS20, DGS30 | first day all seven exist |

Start dates and their reasons are exactly those of the Pillar 11 pre-registration (floats after
Bretton Woods, AUD and NZD floats, SEK and NOK leaving the ECU peg, the euro launch).

- **Returns:** daily log returns of the series as stored, as in Pillar 11: no forward filling,
  a missing day makes the next return span the gap, zero returns kept. A single series is a
  long position of one unit (long the foreign currency against the dollar, long the bond index).
- **UST 30Y:** target days from 2002-02-19 to 2006-02-08 are dropped from every backtest of the
  30Y series and of any book holding it, as Pillar 11 did; the models still run through them.
- **Data through:** the last date in the warehouse when the study is run, stated in the
  results. Results reproduce with the reader's own free FRED key and will move as data arrives.

## 3. Portfolios
1. **The 16 single series.**
2. **Equal-risk book** (ADR-0043): long-only equal-risk-contribution weights on all 16 series,
   from the covariance of the previous 756 daily returns (three years), refitted on the first
   trading day of each month and held as fixed fractions until the next refit. The book starts
   on the first month-start when all 16 series have 756 returns (EUR from 1999, so early 2002).
   Book log return: $\ln\big(1 + \sum_i w_i (e^{r_i} - 1)\big)$ (ADR-0041).
3. **Trend book:** the daily net returns of Pillar 7's registered H4b strategy (volatility-scaled
   time-series momentum on the same 16 series, monthly decisions, gross leverage capped at 4),
   with no change to its rules. The return measured is the daily **excess return over USD
   cash**, the same quantity Pillar 7 tested: the log change of the weights engine's net asset
   value minus the log of that day's cash growth factor from Pillar 7's market accruals. **It ends with the month after Pillar 7's last registered decision
   (2026-11-30).** Pillar 7's forward holdout (every return from the first decision on or after
   2027-01-01) is sealed until 2029; Pillar 9 must not compute or look at any trend-book return
   inside it.

## 4. Forecasts
- **Methods** (ADR-0040, step 9.1): historical simulation on 250 days; EWMA normal (lambda 0.94,
  started from the first 250 returns); GARCH(1,1)-t parametric; FHS on GARCH(1,1)-t residuals;
  GARCH-EVT with a GPD on the largest 10% of standardised losses. Monte Carlo is not a
  separate method: it equals GARCH-t up to simulation error (tested).
- **Levels:** 99% VaR; 97.5% VaR and ES.
- **Horizon:** 1 day. Each forecast for day t uses returns up to t - 1.
- **Refits** (ADR-0041): GARCH-based methods refit every 21 trading days on an expanding window;
  the first refit uses the first 1,000 returns of each portfolio, and forecasts start there. A
  failed refit keeps the previous fit. Because Pillar 11 already showed boundary failures on GBP
  and JPY, the share of failed refits is reported for every series and method, and an
  exploratory run accepts boundary fits (persistence at least 0.999), as Pillar 11's
  sensitivity did.
- **Evaluation sample per portfolio:** every day on which all five methods have a forecast.
  For the books, the same rule applies to the book's own return series; models are fitted to
  the book return, not to its positions.

## 5. Confirmatory tests
All at 5%, per portfolio (18) and method (5), so 90 cells per family. Adjusted and raw p-values
are both reported.

| ID | Question | Method | Decision rule |
|---|---|---|---|
| H1 | Right coverage and no first-order clustering of 99% VaR breaches? | Christoffersen conditional coverage (Kupiec + independence, chi-square, 2 df) | Holm across the 90 cells |
| H2 | Are breaches unpredictable? | Engle-Manganelli DQ (four lagged hits and VaR, ADR-0042), **p-value from 10,000 simulated iid Bernoulli(0.01) hit sequences with the realised VaR path as the regressor**, because the chi-square version over-rejects (step 9.2) | Holm across the 90 cells |
| H3 | Is 97.5% ES right? | Acerbi-Szekely Z2, one-sided, p-value from 4,000 simulations of each forecast's own predictive law (ADR-0042) | Holm across the 90 cells |
| H4 | Do GARCH-based methods beat historical simulation? | Diebold-Mariano on the FZ0 loss of 97.5% VaR and ES, Newey-West variance, two-sided; GARCH-t, FHS, GARCH-EVT and EWMA normal each against HS-250: 4 x 18 = 72 tests | Holm across the 72; significant wins and losses listed |

Kupiec and Christoffersen independence are reported as the parts of H1, and the Basel traffic
light zone per calendar year as a description, never as a test.

## 6. Exploratory (reported, never called confirmatory)
- **Stress windows** (definitions in `risk/stress.py`, fixed here): 1994 bond rout
  1994-02-01 to 1994-11-30; 2008 crisis 2008-09-01 to 2008-12-31; March 2020 2020-02-20 to
  2020-04-30; 2022 rates shock 2022-01-03 to 2022-10-31. For each portfolio: total loss, worst
  day, maximum drawdown, and each method's breaches inside the window.
- **Calm and stressed correlation:** correlation matrices of the 16 series inside the stress
  windows against outside them; Longin-Solnik exceedance correlations at the 5% tails.
- **Copulas:** Gaussian and t copulas fitted to the GARCH-t standardised residuals of the 16
  series over the full sample; nu, AIC and the implied joint-crash probabilities; a Monte
  Carlo VaR and ES of the equal-risk book with each copula and FHS margins.
- **Curve shocks:** level, slope and curvature shocks of 3 daily standard deviations from a PCA
  of the seven yields' daily changes (full sample), at 1 and 10 days, applied to a book of the
  seven par bonds with equal-risk weights at the data-through date.
- **Reverse stress:** the worst loss inside the 99% chi-square plausibility region for that
  bond book, and how much of it is a level move.
- **10-day sensitivity:** non-overlapping 10-day blocks; square-root-of-time 99% VaR against
  10-day VaR simulated forward from each method's GARCH fit; Kupiec on the blocks. Overlapping
  windows are not tested.
- EGARCH-t in place of GARCH-t (Pillar 11 found EGARCH best on mid-curve Treasuries).
- Results split by decade and before and after 2008.

## 7. What will be published
A README section generated from the results (no hand-typed numbers): per-portfolio tables of
breach rates and test results, Z2 and FZ0 tables, the stress tables, charts in light and dark,
the data-through date, and this document. Daily VaR and ES forecasts are written in a dated
form so Pillar 12 can score them. Any deviation from this plan goes in a dated "Deviations"
section below, with the reason.

## 8. Multiple testing in one place
Four confirmatory families: H1 (90 tests), H2 (90), H3 (90), H4 (72). Holm's step-down
correction within each family at 5% family-wise error, as Pillar 11 did per question. No
correction across families: they answer different questions and each is reported separately.
Nothing in sections 3 to 5 is tuned after the data are seen: no other window, level, tail
share, refit frequency, benchmark or sample for a confirmatory result.

## 9. Choices for the owner to confirm before approval (drafted with a recommendation)
1. **Equal-risk book:** all 16 series, three-year covariance, monthly refits, starting early
   2002 (recommended). Alternative: let series enter as they get three years of history, which
   starts the book in 1976 but changes its membership over time.
2. **FZ0 benchmark:** historical simulation (recommended, the industry default and the Nolde and
   Ziegel "standard model"). Alternative: GARCH-t.
3. **DQ critical values by simulation** (recommended, because of the measured over-rejection).
   Alternative: chi-square, read with the 10% size in mind.
4. **Holm within each of the four families** (recommended). Alternative: one family of 342.
5. **Stress window dates** in section 6 (proposed by the worker; dates chosen from the event
   history, not from the data).
6. **Trend book from Pillar 7's daily net asset value**, ending before Pillar 7's sealed forward
   holdout (recommended). Checked: the weights engine returns a daily NAV, so daily returns
   exist. Alternative: drop the trend book, keeping Pillar 7's holdout fully untouched by any
   new computation on that strategy.

## Deviations
None yet.
