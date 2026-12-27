# Pillar 13: regime models on FX and Treasuries, and whether they beat volatility rules

## Question
Markets seem to move between calm and turbulent spells. A hidden Markov model puts a
probability on which spell we are in. Does sizing a position with that probability, in real
time and after costs, beat the volatility rules we already have: GARCH-t volatility targeting
from Pillar 11, and a simple EWMA volatility threshold?

## Why it matters
Regime models are everywhere in practice: risk-on and risk-off switches, regime-aware
allocation, stress overlays. They are also easy to fool yourself with. A model fitted to the
whole sample uses smoothed probabilities that know the future, and a two-state model will
"find" regimes in any series whose volatility clusters, whether or not distinct regimes exist.
This pillar builds the model from scratch, measures those traps on simulated data first, and
then asks the real-data question under a pre-registration, comparing each regime rule only
with a volatility rule of the same kind.

## What was built
Design: [regimes.md](../../design/regimes.md). Decisions:
[ADR-0080](../../decisions/ADR-0080-pillar13-scope.md) (scope),
[ADR-0081](../../decisions/ADR-0081-regime-conventions.md) (conventions) and
[ADR-0082](../../decisions/ADR-0082-change-points-and-baseline.md) (change points and the threshold
baseline).

1. **Markov-switching model (13.1).** Gaussian k-state mean and variance switching with the
   Hamilton filter, Kim smoother, Baum-Welch EM and Viterbi, all in log space; states sorted
   by variance. Real-time probabilities come from expanding refits every 21 days, with
   parameters frozen between refits. Tested against statsmodels `MarkovRegression` (exact at
   given parameters), parameter recovery on the Pillar 5 regime generator, and a no-look-ahead
   test: cutting the data after any day leaves that day's probability unchanged.
2. **Change points and the baseline (13.2).** PELT (checked against unpruned optimal
   partitioning and against `ruptures`), Bayesian online change points with a conjugate
   Normal-Gamma prior, and the EWMA volatility threshold.
3. **Simulation study (13.3), `qrf study pillar13`.** Detection delays, regimes "found" in pure
   GARCH data, and all four rules on markets with and without true regimes.
4. **Pre-registration (13.4).** [PREREGISTRATION.md](PREREGISTRATION.md), approved by the
   owner and tagged `pillar13-preregistration` before any real-data statistic.
5. **Real-data study (13.5), `qrf study pillar13-real`.** 16 series (9 currencies, 7 Treasury
   maturities), two- and three-state models, six rules at 0x to 3x costs, 32 confirmatory
   tests with Holm, the exploratory set, change points, and a dated table of next-day regime
   probabilities for every series (`reports/pillar13/real/forecasts/`).
6. **Forward holdout, `qrf study pillar13-holdout`.** Frozen in
   `reports/pillar13/holdout/forward_frozen.json`: rule returns from 2027-12-01, opened once,
   not before 2029-12-01. The command refuses before that date, without the frozen file, or
   once an `OPENED` marker exists, and it writes the marker before computing anything.

## Results
Generated numbers: [README, Pillar 13](../../../README.md#step-135-real-data-pre-registered).
Tables: `reports/pillar13/` (simulation) and `reports/pillar13/real/` (real data). Data
through 2026-12-04 for the FX fixings and 2026-12-09 for the Treasury yields; run from commit
`64c995b` with no uncommitted files (`reports/pillar13/real/manifest.json`), results
committed unchanged in `80d2ced`. This is run 3; run 2 (`e21d275`, results `389b6b0`) gave
identical tests and differed only in four descriptive columns of the three-state rules (see
Deviations). The real-data results reproduce with your own free FRED key
and will move as new data arrives. The simulation results reproduce exactly.

**Simulation (step 13.3).** The real-time filtered probability is almost as accurate as one
using the true parameters, and needs a median of 1 day to see a calm-to-turbulent switch and
3 days for the reverse. BIC prefers two states in every pure GARCH path, so volatility
clustering alone looks like regime switching. When true regimes exist, regime targeting beats
GARCH-t targeting by a few hundredths of a Sharpe ratio. On pure GARCH data it loses by about
as much.

**H1: regime targeting against GARCH-t targeting** (`tests.csv`). Not significant after Holm
on any of the 16 series. The difference is positive on 11 of 16, with a median of +0.03
Sharpe. This is the size of gain the simulation predicted, and the plan said in advance that a
per-series bootstrap would usually be unable to detect it.

**H2: binary regime against binary threshold.** Not significant after Holm on any series.
Positive on 5 of the 15 computable series; median -0.00. The smallest uncorrected p-value of
all 32 tests is 0.040 (EUR, H2, where the regime rule is worse), which is far from surviving a
family of 32. UST10Y's H2 is not computable: the real-time two-state model put the turbulent
state at a probability of 0.5 or more on every scored day, so the binary regime rule was never
invested. It counts as p = 1 under the owner's decision of 2026-12-26.

**Costs.** Median net Sharpe of regime targeting is 0.01, -0.03, -0.04 and -0.06 at 0x, 1x,
2x and 3x costs, against -0.04, -0.07, -0.08 and -0.09 for GARCH-t targeting and 0.13 for
buy and hold. Regime targeting trades about twice as much (median daily turnover 4.9% against
2.5%), but stays slightly ahead at every cost level. Neither targeting rule beats buy and hold
on the median series.

**Risk.** Both targeting rules cut the volatility of volatility against buy and hold (medians
0.24 and 0.12 against 0.38). GARCH-t targeting steadies risk more than regime targeting does,
which fits a probability that jumps between two variance levels.

**Exploratory.** Three states change little: the H1 difference is positive on 10 of 16 series
and the H2 difference on 8 of 16, none significant at an uncorrected 5%. Regime targeting
against EWMA targeting: median +0.01. The H1 difference is a little larger from 2008 on
(median +0.03, positive on 13 of 16) than before (+0.00). At 0x costs H1 is positive on 14 of
16 series, so part of what costs take away is the regime rule's extra trading.

**Change points (description only).** PELT breaks fall within a month of March 2020 on all 16
series, Lehman on 13, and the euro crisis on 15, but near the ERM crisis on none of the 12
series that cover it and the Swiss franc floor removal on only 2 of 16. The full-sample fits
put the turbulent state's volatility at a median 2.2 times the calm state's.

**Refits.** The regime model's highest failed-refit rate is 3.2% (three states, UST20Y), below
the plan's 5% trigger. Warm refits stopped at the 50-iteration cap before converging on 4% of
two-state refits and 11% of three-state ones. The GARCH-t baseline failed on 224 of 595 refits
for GBP, 215 of 595 for JPY and 31 of 546 for UST30Y, the same counts as Pillar 11's registered
run.

## Deviations
All dated in the pre-registration's [Deviations](PREREGISTRATION.md#deviations) section:
- **2026-12-26.** The first real run (from `928be9b`) crashed before saving anything, because
  a binary rule was out of the market for a whole test window, so its Sharpe ratio did not
  exist. No statistic was seen. The owner decided such a comparison is "not computable" and
  counts as p = 1 in the Holm family. The fix and the fuller reading of "costs at 0x, 2x and
  3x" (H1 and H2 bootstrapped at each cost) were committed before the second run, which is
  the one reported.
- **2026-12-27.** Turnover, average leverage, days at the cap and days invested of the
  exploratory three-state rules were taken from the two-state weights. These columns are
  wrong in run 2's `metrics.csv`. The owner chose a full re-run: run 3, on unchanged data,
  matches run 2 everywhere except those 324 cells.
- **2026-12-27.** Tripped checks: GARCH-t failed refits on GBP, JPY and UST30Y (inherited
  from Pillar 11's registered baseline), and EWMA targeting at the cap on 11.9% of UST2Y days.

## What went wrong and how I found it
- **Three runs.** Run 1 crashed, run 2 had the descriptive-column bug, and run 3 is reported.
  Each one is in git history, and each change between runs is dated in the pre-registration.
- **The first run crashed after 2 hours 20 minutes.** A rule that never invests has no Sharpe
  ratio, and the shared `sharpe()` function rightly refuses to return one. The pre-registration
  had not said what to do, so the decision went to the owner instead of being patched quietly.
  The second run also guards the per-rule measures (a nearly flat rule scaled to 10%
  volatility can show a day below -100%) and the chart-only full-sample fit, so a single odd
  series cannot stop the run.
- **A lookup used a suffixed rule name.** Reading the second run's `metrics.csv`, the
  three-state binary rule was invested on exactly the same share of days as the two-state rule
  on all 16 series. Two different models agreeing to the last digit was the giveaway. The
  cause was `"binary regime weights"` not being recognised as a regime rule.
- **The synthetic end-to-end test did not catch it**, because it checked only row counts.
  The new test gives the two models different weights and checks each row.

## Limitations
- The full history is not a clean test: Pillars 2, 4, 6, 7 and 11 used the same series before
  this plan was written (pre-registration section 2). The forward holdout is the clean test,
  and it is small: about 500 daily returns per series.
- Gaussian states. Fat tails within a state push the model towards more, shorter turbulent
  spells.
- On series whose first 1,000 returns were unusually calm (UST10Y from 1962), the real-time
  model can label almost everything after them as turbulent, which is what stopped the binary
  rule from ever investing there.
- One cost model (Pillar 11's), daily rebalancing and no execution lag beyond the next day.

## What a strict reviewer would still flag
- 11% of three-state warm refits stop at the iteration cap. They are valid fits, but not
  fully converged.
- Viterbi paths are not charted (the plan allows them for charts only); the smoothed
  probabilities are.
- The "within a month" window for matching PELT breaks to events was chosen when writing the
  report, not registered. That table is descriptive.
- The fix commit `11a51c4` on its own does not pass the test suite, because one of its tests
  needs the report module added two commits later. The branch head passes.

## Next steps
- Open the forward holdout once, not before 2029-12-01, in a commit tagged
  `pillar13-holdout-opened`.
- Agree the record format with the Pillar 12 worker, then log the monthly volatility
  probability to the ledger (nothing has been logged yet).
