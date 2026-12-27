# Pillar 9: a risk engine for VaR and ES, and how its forecasts backtest on real data

## Question
Which of the standard one-day VaR and ES methods give forecasts that pass formal backtests on
public FX and Treasury data, and do the GARCH-based methods beat historical simulation, the
industry default?

## Why it matters
Every bank market-risk desk produces daily 99% VaR and, since the FRTB, 97.5% expected
shortfall, and has to defend the choice of method to a regulator with backtests. Many
published comparisons test one or two methods on equity indices with a single coverage test.
This pillar builds the methods behind one interface, measures how much each backtest can
actually detect before touching real data, pre-registers the comparison, and then runs it once
on 16 series and two books.

## What was built
Design: [risk.md](../../design/risk.md). Decisions: ADR-0040 (scope), ADR-0041 (units and
conventions), ADR-0042 (backtest conventions), ADR-0043 (books, copulas and stress).

1. **Risk measures** (step 9.1, PR #40). A `RiskMeasure` protocol in `src/quant_research/risk/`
   with historical simulation, EWMA normal, GARCH-t parametric, filtered historical simulation
   (FHS), GARCH-EVT (a GPD on the largest 10% of standardised losses) and Monte Carlo. Known
   answers: Monte Carlo VaR converges to analytic normal VaR, closed-form normal and t ES, the
   GPD recovers the shape of simulated Pareto tails, and bad inputs fail loudly.
2. **Backtests** (step 9.2, PR #44). Kupiec, Christoffersen independence and conditional
   coverage, the dynamic quantile (DQ) test, the Basel traffic light, Acerbi-Szekely Z2 with
   simulated critical values, and the FZ0 comparative backtest with a Diebold-Mariano test.
   Size and power measured on simulated GARCH-t markets where the true VaR is known.
3. **Books, copulas and stress** (step 9.3, PR #48). Book aggregation, d-dimensional Gaussian
   and t copulas, calm against stressed correlation, the registered stress windows, curve PCA
   shocks, a reverse stress search and a 10-day horizon check.
4. **Pre-registration** (step 9.4, PR #50), approved by the owner and tagged
   `pillar9-preregistration` before any real-data number: [PREREGISTRATION.md](PREREGISTRATION.md).
5. **Real-data study** (step 9.5). Two registered pieces were coded first: DQ with simulated
   critical values (its size checked on the simulated oracle: 4.8%, 3.9% and 5.5% at 250,
   1,000 and 2,500 days, against about 10% with chi-square values), and Pillar 7's trend book
   as a daily excess return over cash, guarded so no return from Pillar 7's sealed holdout can
   be computed. Z2 draws its null from each forecast's own law (`risk/predictive.py`). The
   study code was committed (11dd8cf) and pushed before it ran; it ran once and the results
   were committed unchanged (b6e7904).

## Results
Generated numbers: [README, Pillar 9](../../../README.md). Tables: `reports/pillar9/`
(simulation) and `reports/pillar9/real/` (real data, data through 2026-12-09, run from commit
`11dd8cf` with no uncommitted files). The real-data numbers reproduce with your own free FRED
key and will move as new data arrives; the simulation numbers reproduce exactly.

**Confirmatory** (Holm within each family; 18 portfolios, 5 methods)
- **H1, conditional coverage of 99% VaR:** 46 of 90 cells rejected. Historical simulation and
  EWMA normal are rejected on all 18 portfolios. The GARCH methods are rejected on 3 or 4 each
  (GARCH-t 4, FHS 3, GARCH-EVT 3), so they pass on 14 or 15 of 18.
- **H2, DQ with simulated p-values:** 48 of 90 rejected: HS 18, EWMA 17, GARCH-t 6, FHS 4,
  GARCH-EVT 3.
- **H3, Z2 for 97.5% ES:** 31 of 90 rejected: EWMA 17, GARCH-t 6, HS 3, FHS 3, GARCH-EVT 2.
  HS breaches too often at 99%, but its ES is rejected on only 3 portfolios.
- **H4, FZ0 loss against HS:** 30 of 72 comparisons are significant, all in favour of the
  other method; none loses to HS. GARCH-t wins on 8 portfolios, FHS and GARCH-EVT on 9 each,
  EWMA on 4. **The other 42 are not significant**: on the 2Y, 3Y, 5Y and 10Y Treasuries no
  GARCH method beats HS after Holm, and on EUR, NZD, JPY, UST20Y and UST30Y the wins are only
  at a raw 5%.
- Against the expectations stated in advance: HS and EWMA did fail most often (36 of the 46
  H1 rejections). The GARCH methods beat HS significantly in only 26 of 54 comparisons, not
  "most", so that expectation held only in part.

**Exploratory** (no family-wise claims)
- GARCH-t refits failed on the stationarity boundary for 38% of refits on GBP, 36% on JPY,
  21% on the trend book and 6% on the 30Y; accepting boundary fits removes all failures and
  leaves the raw rejection counts unchanged (H1 25 of 54, H3 19 of 54).
- EGARCH-t in place of GARCH-t: ES rejections at a raw 5% fall from 19 to 4 of 54 and wins over
  HS rise from 42 to 53 of 54; coverage rejections are about the same (26 against 25).
- Traffic light: HS has 25 red portfolio-years of 786, EWMA 11, GARCH-t and FHS 1 each,
  GARCH-EVT none.
- Stress windows: HS breaches pile up in the 2022 rates shock (11 on the 10Y and 10 on the
  equal-risk book, against about 2 expected); the GARCH methods have 2 to 5 there.
- Ten-day VaR: square-root-of-time and the simulated GARCH 10-day VaR give similar breach
  rates (1.19% against 1.21% for GARCH-t); the simulated FHS and EVT 10-day VaRs are about 7%
  below the rule and breach more (1.32% and 1.28%).
- Correlation is not higher inside the stress windows on average (FX pairs 0.51 calm against
  0.50 stressed; Treasury pairs 0.84 both), but the t copula (nu 13.7) fits better than the
  Gaussian (AIC lower by about 3,600) and puts the chance of all 16 series falling below their
  1% quantile together at 2.1e-6 against 8.0e-8.
- A 3 sd level shock costs the equal-risk par-bond book 0.96% in a day; the worst plausible
  scenario in the 99% region costs 1.38% and is entirely a level move.

## Limitations
- The series are not fresh: Pillars 2, 4, 6, 7 and 11 used them (listed in the
  pre-registration).
- Christoffersen independence and DQ run across the gap left by the dropped 30-year window.
- The copula and curve tables use one full-sample fit each, so they describe the past rather
  than forecast it.
- Daily forecasts are kept, dated, in the data folder and are not committed or logged to the
  Pillar 12 ledger.
