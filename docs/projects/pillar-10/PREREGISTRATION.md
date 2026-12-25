# Pre-registration: which allocation method survives out of sample?

**Status: DRAFT, not approved.** Written 2026-12-25 by the Pillar 10 worker. It becomes binding
only when the owner approves it explicitly (to the coordinator) and the coordinator tags the
merge commit `pillar10-preregistration`. Until then no real-data statistic of this study is
computed. Any later change is a new, dated section at the end; nothing above it is edited.

Definitions and code: `docs/design/portfolio.md`, `src/quant_research/portfolio/`,
ADR-0050 to ADR-0054.

## 0. Open choices for the owner (to settle before approval)
Each has a recommendation; the text below is written as if the recommendation is accepted and
will be edited before approval if it is not.

| # | Choice | Options | Recommended, and why |
|---|---|---|---|
| A | Constraint for the headline | (1) long only, fully invested; (2) shorts allowed where defined | (1). It is the comparison 1/N is judged on, and the simulation (step 10.2) showed unconstrained sample mean-variance running about 49 times gross exposure. Unconstrained versions are reported as exploratory |
| B | Estimation window | (1) rolling 60 months; (2) rolling 120 months; (3) expanding | (1). With 120 months the first decision moves to 1995 and the test loses a fifth of its months; expanding windows mix very different rate regimes. 120 months and expanding are exploratory |
| C | Headline metric and test | (1) net Sharpe ratio, each method against 1/N with the Ledoit-Wolf (2008) test, Holm across 7; (2) certainty equivalent at gamma = 5 | (1). Scale-free and already in the toolkit (`pairs.sharpe_diff`); CE depends on the leverage of each method |
| D | Forward holdout | (1) from 2027-01-01, opened once not before 2029-01-01 (as Pillar 7); (2) from 2027-07-01, opened 2029-07-01 | (1). Same calendar as Pillar 7, so both holdouts can be opened together |

## 1. Question and expected answers
**Question.** On 7 Treasury par-bond indices and 9 currencies, rebalanced monthly, does any of
seven estimated allocation methods deliver a higher net Sharpe ratio than 1/N?

**Expected answers, stated in advance:**
- Minimum variance and HRP beat 1/N, because 1/N spreads capital equally across assets whose
  volatilities differ more than tenfold, so it is dominated by the currencies and the long
  bonds. This is what the bonds-and-currencies simulation showed (step 10.2). Whether the
  difference is significant after Holm is doubtful: a Sharpe difference test on a few decades
  of monthly data has little power.
- Shrunk mean-variance has the highest turnover and the widest spread of outcomes, and does
  not beat 1/N significantly (DeMiguel, Garlappi and Uppal 2009; step 10.2).
- Minimum variance concentrates in the 2-year index for most of the sample.

A null result will be reported as plainly as a positive one.

## 2. What has already been seen (disclosure)
This is not a fresh test of the past. Before this document was written:
- **Pillar 2** published descriptive statistics (returns, volatilities, correlations) of these
  currencies and of the bond indices.
- **Pillar 4** ran 546 single-asset timing rules on the currencies and on the 2Y, 5Y, 10Y and
  30Y indices; development, holdout A and the original currency holdout were opened. So the
  long Treasury rally since the 1980s and the rough size of each asset's buy-and-hold return
  were known.
- **Pillar 6** ran pair and butterfly tests on the Treasury curve and on FX pairs, which
  required correlations between tenors and between currencies.
- **Pillar 7** built carry-inclusive currency excess returns and ranked currencies on their
  differentials and on past returns; its full-history results (FX carry, the Fama regression,
  bond carry, momentum) are published. The dollar factor DOL, which is 1/N on the nine
  currencies, was reported there.
- **Pillar 11** forecast the volatility of all 16 series and published volatility-targeting
  results, so their volatility levels and dynamics are known.
- **Pillar 10 steps 10.1 to 10.4** used simulated data and known answers only. While writing
  this document only each series' first and last dates were looked at.

Every method here uses these same series. The full-history results are reported with this
disclosure. The clean test is the forward holdout (section 7).

## 3. Data (public only, ADR-0015; no new sources for the headline)
- **Treasury indices (7):** par-bond total-return indices at 2, 3, 5, 7, 10, 20 and 30 years
  (ADR-0017). Excess return: monthly total return minus USD cash (fed funds accrued).
- **Currencies (9):** EUR, GBP, AUD, NZD, JPY, CHF, CAD, NOK, SEK against USD (FRED H.10,
  USD per unit). Excess return: spot change plus the foreign short rate minus the USD rate,
  accrued as the Pillar 7 engine accrues it, with monthly OECD rates lagged one month
  (ADR-0008, ADR-0030).
- **The 30-year between 2002-02-19 and 2006-02-08** is not a market yield (Pillar 11
  deviation). The UST 30Y is ineligible at decisions whose lookback or holding month touches
  that window; the other 15 assets carry on.
- Live data: results state their "data through" date and reproduce with the reader's own free
  FRED key.

## 4. Common rules
- **Decisions** at the Pillar 7 month ends, filled at the next value (`next_open`, ADR-0009),
  held to the next decision; drift trades back to target pay costs too.
- **Returns used for estimation:** the last 60 monthly simple excess returns (decision to
  decision) known at the decision (choice B). Simple returns, per ADR-0051.
- **Eligibility:** an asset enters a decision if it has a price that day, a known rate where
  needed, and all 60 monthly returns in the window. Methods run on the eligible set; others get
  zero weight. A decision needs at least 8 eligible assets, else the portfolio holds cash and
  that month is excluded from every test.
- **Engine:** the Pillar 4 weights engine. Costs one way: FX 1 bp, Treasury indices 2 bp, as
  in Pillar 7, swept at 0x, 1x, 2x and 3x. Initial position all cash. Look-ahead checked by
  the engine's truncation check.
- **Measured:** monthly net excess return over USD cash, from one fill to the next.

## 5. Methods (the trials)
Eight methods, all long only and fully invested (choice A), with the definitions and
conventions of ADR-0050 and ADR-0051 (`portfolio.allocators.standard_methods`):

| # | Method | Estimator |
|---|---|---|
| 1 | 1/N (benchmark) | none |
| 2 | Inverse volatility | sample variances |
| 3 | Minimum variance | sample covariance |
| 4 | Minimum variance | Ledoit-Wolf (identity target) |
| 5 | Minimum variance | OAS |
| 6 | Shrunk mean-variance, gamma = 5 | Ledoit-Wolf covariance, Bayes-Stein means |
| 7 | Equal risk contribution | sample covariance |
| 8 | HRP (single linkage, Lopez de Prado 2016) | sample covariance |

Sample minimum variance on 60 months of 16 assets is invertible; if any decision's sample
covariance fails the Cholesky check, method 3 holds the previous weights that month and the
count is reported. Any `OptimisationError` is handled the same way and counted. Nothing is
tuned: no other window, gamma, linkage or estimator is tried for a headline result.

## 6. Tests and decision rules
| ID | Question | Method | Decision rule |
|---|---|---|---|
| H1 | Does method k (2 to 8) have a different net Sharpe ratio from 1/N? | Ledoit-Wolf (2008) studentised circular block bootstrap of the monthly Sharpe difference (`pairs.sharpe_diff.sharpe_difference(a, b, block=6, reps=5000, seed=2026)`), which returns a two-sided p-value | Holm across the 7 tests at 5% family-wise error. A method beats 1/N if its Holm-adjusted p is below 0.05 and its Sharpe difference is positive; one below 0.05 with a negative difference is reported as losing. Adjusted and unadjusted p-values reported |
| H2 | Is the best method's Sharpe ratio real once eight trials are counted? | Deflated Sharpe ratio (`validation.sharpe.deflated_sharpe`) of the method with the highest full-history net Sharpe: per-month Sharpe, its skewness and kurtosis, the variance of the eight methods' per-month Sharpe ratios, and the effective number of trials from `validation.sharpe.effective_number_of_trials` on the eight monthly return series | report DSR; called significant only if above 0.95 |
| H3 | Would picking the in-sample best method have overfitted? | Probability of backtest overfitting by CSCV (`validation.pbo.cscv(returns, n_blocks=16)`) on the (months, 8) matrix of monthly net returns on common dates | report PBO; no threshold, reported as is |

**Reported alongside, no decision:** annualised net Sharpe, volatility, worst drawdown,
annual turnover, average number of assets held, maximum weight, average risk contribution by
asset class, cost sweep, results before and after 2008-12-31.

## 7. Periods and the forward holdout
- **Full history:** from the first decision with at least 8 eligible assets and a full window
  to the last decision allowed by the data. Both ends are set by the series' start dates and
  rate availability, and are reported. The OECD monthly rates stopped on 2026-10-01 when
  Pillar 7 ran; the exact end is reported as the "data through" date.
- **Freeze:** when the full-history results are committed, code and document are frozen in a
  commit tagged `pillar10-full-history`.
- **Forward holdout:** every monthly return from the first decision on or after 2027-01-01,
  opened once, not before 2029-01-01, in a commit tagged `pillar10-holdout-opened`, and
  reported unchanged (choice D). With about 24 months no significance test is applied: for
  each method the holdout reports the Sharpe difference against 1/N and whether its sign
  matches the full history.

## 8. Descriptive and exploratory parts (no tests)
- **Curve models** (ADR-0053) on the Treasury par curve from 1993-10-01, on the tenors present
  every day, without the 30-year: daily Svensson fits to par yields, fit RMSE by year, PCA of
  daily changes (variance explained by the first three factors) and Nelson-Siegel factor
  paths. If the coordinator adds the GSW collector, the gap between our fitted zero curve and
  GSW's, read as a difference of inputs, not fit error.
- **Short rates:** Vasicek and CIR fitted by exact MLE to the monthly 3-month Treasury
  constant-maturity yield, with parameter standard errors, reported as descriptions of the
  series, not as pricing models.
- **Factors** (ADR-0054): curve level, slope and curvature, FX dollar and carry factor series,
  and the exposures of the eight allocation portfolios and of the Pillar 7 strategies to them,
  with Newey-West t-statistics. No new trading claim.
- **Sensitivities:** 120-month and expanding windows; unconstrained minimum variance and
  mean-variance; EWMA covariance (lambda 0.94) in place of the sample covariance for methods
  3, 7 and 8; Treasuries only and currencies only.

## 9. Checks already done before any real data
Steps 10.1 to 10.4 (PRs #39, #46, #49, #51): shrinkage equal to scikit-learn; closed-form
minimum variance and mean-variance; ERC equal contributions; HRP equal to the paper's code;
the DeMiguel et al. pattern reproduced on simulated markets; GSW parameters rebuilding the
published yields; Vasicek and CIR parameter recovery and bond prices against Monte Carlo;
factor definitions pinned on simulated carry markets.

## 10. What will be published
A README section generated from the results (no hand-typed numbers), charts in light and dark,
tables of every headline and "reported alongside" number, and this document. Any deviation is
listed below in a dated section with the reason.

## Deviations
None yet.
