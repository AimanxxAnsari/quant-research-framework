# Pillar 11: volatility forecasts on FX and Treasuries, and what they are worth

## Question
Does anything forecast daily volatility better than a plain GARCH(1,1) on public FX and
Treasury data? Does asymmetry (GJR) help? And is a better forecast worth anything once it is
used to size a position, after costs?

## Why it matters
Every risk system and every vol-targeted fund depends on a variance forecast. Banks' risk
teams and systematic desks have to choose a model, and the choice is often justified by an
in-sample fit or a loss that quietly rewards biased forecasts. Patton (2011) showed that most
popular losses rank forecasts wrongly when the target is a noisy proxy such as a squared
return. This pillar compares the usual models with losses that stay honest, pre-registers the
real-data comparison, and then asks the economic question directly through volatility
targeting. Pillar 9 (risk engine) reuses the forecasts.

## What was built
Design: [volatility.md](../../design/volatility.md). Decisions:
[ADR-0060](../../decisions/ADR-0060-pillar11-scope-on-public-data.md) (scope) and
[ADR-0061](../../decisions/ADR-0061-volatility-forecast-conventions.md) (conventions).

1. **Scope on public data** (ADR-0060). The roadmap row listed HAR-RV and the variance risk
   premium. Both need data we do not have: realised variance needs intraday prices, and the
   VRP needs implied volatility indices (VIX, MOVE), which are vendor data (ADR-0015). HAR
   runs on squared daily returns instead, and the VRP is replaced by volatility targeting,
   which measures the economic value of a forecast (Fleming, Kirby and Ostdiek 2001; Harvey
   et al. 2018).
2. **Nine models behind one interface** (step 11.1, PR #18). A `VolatilityModel` protocol in
   `src/quant_research/vol/`: GARCH, GJR and EGARCH with normal and Student-t errors (fitted
   with `arch`), a direct multi-horizon HAR on squared daily returns, EWMA (lambda 0.94) and
   a 21-day rolling mean. A rolling forecaster refits on a schedule and records failed
   refits. A GARCH-family simulator returns the true variance, so every model is checked
   against known answers: parameter recovery, the closed-form multi-step forecast, and no
   look-ahead (cutting the data after an origin never changes that origin's forecast).
3. **Forecast evaluation** (step 11.2, PRs #20 and #24). MSE and QLIKE (robust to a noisy
   target), MAE, MSE-log and MSE-SD (not robust), Patton's loss-optimal scales in closed form,
   Mincer-Zarnowitz with Newey-West errors, Diebold-Mariano and the Model Confidence Set.
   `qrf study pillar11` reproduces Patton's result on simulated data and measures the power
   and size of the tests before any real data is touched.
4. **Pre-registration** (step 11.3, PR #22), approved by the owner and tagged
   `pillar11-preregistration` before any real-data statistic:
   [PREREGISTRATION.md](PREREGISTRATION.md). Five tests: H1 to H3 on forecasts (1-day QLIKE),
   H4 and H5 on volatility targeting with GARCH-t.
5. **Real-data study and volatility targeting** (step 11.4, PRs #27 and #31).
   `vol/targeting.py` (weights, duration-scaled Treasury costs, scale-free metrics, a paired
   stationary bootstrap) and `qrf study pillar11-real`: 16 series (9 currencies, 7 Treasury
   par-bond indices), nine models, expanding window refit every 21 days, horizons 1, 5 and
   22 days, Holm within the registered families, an exploratory set and a sensitivity run.

## Results
Generated numbers: [README, Pillar 11](../../../README.md#step-114-real-data-pre-registered).
Tables: `reports/pillar11/` (simulation) and `reports/pillar11/real/` (real data). Data
through 2026-12-04 for the FX fixings and 2026-12-09 for the Treasury yields; run from commit
`e250bd5` with no uncommitted files (`reports/pillar11/real/manifest.json`). The real-data
results reproduce with your own free FRED key and will move as new data arrives. The
simulation results reproduce exactly.

**Simulation (step 11.2, `loss_optimal_scale.csv`, `ranking_runs.csv`, `dm_size.csv`)**
- QLIKE is minimised by 1.00 to 1.01 times the true variance on GARCH-t returns at every
  horizon, MSE by 0.95 to 0.97. MAE against one day of squared returns rewards 0.34 times
  the truth on GARCH-t returns.
- With a 1-day target, MAE, MSE-log and MSE-SD rank half the true variance first in 100% of
  200 simulated markets. QLIKE ranks the true variance first in 90%.
- Power is low. In a market that really is GJR-t, a QLIKE Diebold-Mariano test finds GJR-t
  better than GARCH-t in 33% of ten-year samples at 1 day and 18% at 22 days.
- Size: with two equally good forecasts, DM rejects at 5% in 3.9% of samples with 1-day
  losses and 11.4% with overlapping 22-day losses. So 22-day DM p-values are too small.

**H1: is GARCH(1,1)-N among the best?** (`mcs.csv`, `mean_loss.csv`, `sample.csv`)
- GARCH-N is in the 90% Model Confidence Set for 11 of 16 series: 8 of 9 currencies (not
  CAD) and 3 of 7 Treasuries (7Y, 20Y, 30Y). This matches the prior from Hansen and Lunde
  (2005) on currencies.
- On the 2Y, 3Y, 5Y and 10Y Treasuries GARCH-N is out of the set, and an EGARCH model has
  the lowest mean QLIKE on all four.

**H2: who beats GARCH-N?** (`dm.csv`, Holm across all 128 model and series comparisons)
- 18 of the 128 comparisons beat GARCH-N and 24 lose to it.
- The wins are concentrated. EGARCH-N and EGARCH-t each beat it on the 2Y, 3Y, 5Y and 10Y
  Treasuries and on CAD (10 wins). EWMA beats it on the same four Treasuries (4), HAR on
  the 5Y and 10Y (2), and GJR-N and GJR-t on the 2Y (2). No model beats GARCH-N on any
  other currency.
- The 21-day rolling mean loses on 11 series, HAR on 5, GARCH-t on 3.
- **QLIKE and MSE disagree.** With MSE (the registered secondary loss) no comparison is
  significant after Holm; the smallest Holm p-value is 0.11. The plan says both are shown
  and QLIKE decides. The likely reason is power: MSE is dominated by a few extreme days
  (the simulation shows its sample optimum drifting under fat tails), so its loss
  differences are too noisy to reject anything.

**H3: does asymmetry help?** (`dm.csv`, test `H3-QLIKE`)
- GJR-t never differs from GARCH-t after Holm, on any of the 16 series. Its mean QLIKE is
  lower in 8 and higher in 8. The smallest Holm p-value is 0.096 (UST2Y). Given the 33%
  power found in simulation, this is "no evidence", not "no effect".

**H4 and H5: volatility targeting with GARCH-t, daily rebalancing, 1x costs**
(`vt_metrics.csv`, `vt_tests.csv`, `vt_sample.csv`)
- **H4:** the Sharpe ratio changes significantly after Holm on 3 of 16 series, and all three
  are falls: UST3Y (-0.29), UST5Y (-0.23) and UST10Y (-0.26). The two series where the
  targeted Sharpe is higher, UST20Y (+0.03) and UST30Y (+0.08), are not significant. The
  median targeted Sharpe is -0.07 against 0.13 for buy and hold.
- **H5:** volatility of volatility falls on 16 of 16 series, with the 95% interval below
  zero on all 16. The worst 1% day, compared at matched volatility, is milder on 14 series,
  but the interval excludes zero on only 4.
- **Costs** are not the main story: the median targeted Sharpe is -0.04, -0.07, -0.08 and
  -0.09 at 0x, 1x, 2x and 3x costs, with a median daily turnover of 2.5% of notional.
- **Why the three mid-curve Treasuries lose Sharpe (interpretation, not a test).** The
  target volatility is fixed from each series' first 1,000 returns. For the 3Y, 5Y and 10Y
  those are 1962 to 1966, a very calm period: the target is 0.8%, 1.0% and 1.6% a year
  (`vt_sample.csv`). Average leverage is therefore only 0.34, 0.30 and 0.29. A forecast-scaled
  position holds relatively more in calm years and less in volatile years, so the comparison
  with buy and hold depends on which era earned the bond premium. I have not split the
  Sharpe difference by era in a committed table, so this stays a hypothesis.

**Exploratory** (reported, never called confirmatory)
- 22-day QLIKE on non-overlapping blocks: 15 of 128 comparisons beat GARCH-N at an
  uncorrected 5%. With no correction, about 6 would be expected by chance alone.
- Mincer-Zarnowitz (`mz.csv`): (a, b) = (0, 1) is not rejected for 35% of model and series
  pairs at 1 day, 32% at 5 days and 21% at 22 days. Most forecasts are biased or wrongly
  scaled by this test.
- A ten-year rolling window gives GARCH-N a lower 1-day QLIKE than the expanding window on
  10 of 16 series (`rolling10y.csv`).
- Median rank of GARCH-N among the nine models: 4 before 2008, 3 from 2008 on
  (`subperiod.csv`).
- Across the nine models, a lower 1-day QLIKE goes with a higher net Sharpe at a median
  Spearman correlation of +0.52 (`rank_link.csv`). This is nine points per series and it
  varies a lot: EUR is -0.85 and CHF -0.43.
- The Harvey et al. (2018) design (EWMA with a 20-day half-life, daily rebalancing): median
  Sharpe change against buy and hold -0.08, positive on 3 of 16 series.

**Sensitivity: failed refits** (`sens_*.csv`). Accepting boundary fits as valid takes the
failed refits from 1,209 to almost none (the highest remaining share is 0.1%, GJR-N on
UST3Y) and changes none of the confirmatory counts for H1 to H5.

## Deviations
Three dated entries in the [pre-registration](PREREGISTRATION.md#deviations), all written
before any loss, test or targeting result was read:
1. **The 30Y index from 2002-02-19 to 2006-02-08 is left out of scoring.** DGS30 in that
   window is the 20-year yield plus an extrapolation factor, not a market yield.
2. **Failed refits above the 5% trigger** on GBP and JPY (GARCH-t and GJR-t, 36% to 42%) and
   on the long Treasuries (6% to 8%). Every failure is optimiser flag 8 at the stationarity
   bound (integrated GARCH). Confirmatory results use the registered rule (keep the previous
   parameters); an exploratory run accepts boundary fits.
3. **Days at the 4x leverage cap above 5%** on the UST 2Y for four non-confirmatory models.
   GARCH-t, the model fixed for H4 and H5, is never at the cap. Reported, nothing changed.

## What went wrong and how I found it
- **The constructed 30-year yield was missed in the plan.** Pillar 6 had already found it.
  It came up while checking dates, before any statistic, and became the first deviation.
- **Harvey et al. was misread in the draft plan** as a monthly design. A sanity check before
  approval found they rebalance daily on a 20-day half-life EWMA, so the exploratory
  replication was changed to their real design.
- **The draft said average leverage would stay near one.** It does not: calm early bond
  years give a low target. The claim was removed and the share of days at the cap is now
  reported.
- **The 22-day DM test over-rejects** (10% to 13% at a nominal 5% in step 11.2). Found by
  measuring size in simulation, which is why the 22-day comparison uses non-overlapping
  blocks and stays exploratory.
- **Refit failures.** GARCH-t and GJR-t on GBP and JPY failed in over a third of refits.
  Reading the failing fits showed omega near zero and persistence of 1.000, with `arch`
  stopping at its bound. Restarting from the last good parameters did not help.
- **AUD's short rate is monthly and ends before the FX data,** so the targeting sample now
  ends on the last day every needed rate covers.
- **The forecast cache was keyed on the price file's last date,** which ignores the yields;
  it is now keyed on each series' own last date and length.
- Two draft chart titles stated conclusions before the results existed; they are neutral now.

## Limitations
- **No intraday data.** HAR runs on squared daily returns, so it loses the realised-variance
  information that gives it its edge in the literature. The 1-day target is very noisy.
- **No implied volatility,** so no variance risk premium and no comparison with option-implied
  forecasts.
- **Daily closes only,** with no highs and lows, so no range estimators on real data.
- **The Treasury series are par-bond indices built from constant-maturity yields,** not traded
  bonds. The 0.25 bp yield spread behind their costs is an assumption, not a measurement.
- **Low power.** The simulation says a real GJR effect would be found only about a third of
  the time, so the nulls in H3 and in most of H2 are weak evidence.
- **The leverage target depends on each series' first 1,000 returns,** which for the early
  Treasuries is a calm 1960s window. Sharpe and volatility of volatility do not depend on the
  target's level, but the leverage cap and the era weighting do.
- **The data had been used before.** Pillar 2 described the FX series, Pillar 4 traded the
  currencies and Pillar 6 tested the Treasury curve. None fitted volatility forecasts, but
  the broad facts were known when the plan was written.
- **No long-memory model** (FIGARCH, component GARCH), by choice in ADR-0060.

## What a strict reviewer would still flag
- The generated README says "18 models beat it" where it means 18 of 128 model and series
  comparisons. The wording comes from `studies/pillar11_report.py` and needs a code fix.
- The README H4 sentence ("significantly after Holm in 3 of 16 series; the difference is
  positive in 2") can be read as two of the three significant changes being positive. All
  three are negative. Same generator.
- The explanation for the mid-curve Treasury Sharpe losses (calm 1960s target, low leverage,
  era weighting) is not backed by a committed table. A Sharpe difference by decade for the
  targeted strategy would test it.
- Why EGARCH wins on the 2Y to 10Y Treasuries is not explained. The obvious candidates are
  the log specification handling the very low early volatility, or a level effect in
  yield-driven returns. That would be a new exploratory question.
- QLIKE and MSE give opposite pictures for H2 (42 significant comparisons against none). The
  plan settles which one decides, but a reader should know the result rests on the loss.
- Failed refits are handled by keeping old parameters. The sensitivity run shows it does not
  matter here, but on GBP and JPY the confirmatory GARCH-t is effectively an integrated
  GARCH for long stretches.
- The real-data results are not frozen: they move as FRED revises and extends the series.

## Next steps
- Pillar 9 reuses the `VolatilityModel` forecasts for VaR and expected shortfall.
- Possible exploratory follow-ups, for the owner to decide: why EGARCH wins on mid-curve
  Treasuries, and the targeted Sharpe difference split by era.
