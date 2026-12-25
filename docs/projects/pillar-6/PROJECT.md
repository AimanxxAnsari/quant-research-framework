# Pillar 6: pairs and relative value on public data

## Question
Do standard pairs and relative-value rules (the distance method, OU s-score rules with static
or Kalman hedge ratios, and copula rules) earn more than cash on Treasury curve butterflies and
major currency pairs, once timing, costs, the number of settings tried and a period never used
for design are all taken into account? Does a stop-loss help?

## Why it matters
Pairs and relative-value trades are a standard first strategy for statistical arbitrage desks
and rates relative-value teams, and a standard interview topic. Most published backtests show
them working before costs and on the period that was used to choose them. This pillar builds
the tools properly (cointegration tests, hedge ratios, mean-reversion fits, curve PCA,
copulas), measures on simulated data how much those tools can and cannot detect, and then runs
a pre-registered test on real public data with a holdout opened only once.

## What was built
Design: [pairs.md](../../design/pairs.md). Decisions:
[ADR-0025](../../decisions/ADR-0025-pillar6-on-public-data.md) (scope on public data) and
[ADR-0026](../../decisions/ADR-0026-johansen-restricted-constant.md) (Johansen with a
restricted constant). Learning note:
[pairs-and-relative-value.md](../../learning/pairs-and-relative-value.md).

1. **Building blocks** (PRs #10 to #15), in `src/quant_research/pairs/`: distance,
   Engle-Granger and our own Johansen test; Kalman and rolling hedge ratios; OU fit and the
   Avellaneda-Lee s-score; PCA for stocks and the curve; five copula families. Every piece is
   checked against simulated markets with known answers. The simulation study
   (`qrf study pillar6`) shows low test power on short windows and a weak half-life filter.
2. **Pre-registration** (PR #16), approved by the owner and tagged `pillar6-preregistration`
   before any real-data statistic: [PREREGISTRATION.md](PREREGISTRATION.md). 73 trials in three
   families (8 Treasury butterflies, 6 hand-picked FX pairs, and a 36-pair FX screen), each
   with a stop-loss twin, tests H1 to H6, development to 2019, holdout A from 2020, holdout B
   from 2027-12-01.
3. **Study code** (PR #21): distance rule and stop-loss layer, butterfly bond weights and
   Treasury costs, a Ledoit-Wolf Sharpe difference test, per-half-year signal builders,
   per-asset costs in the backtest engine, and `qrf study pillar6-real`, which refuses to run
   before the registration tag. A synthetic end-to-end test runs every trial.
4. **Development run** (PR #29), results committed unchanged. Two dated Deviations: a pair
   calendar fix before any result, and a family-matrix bug found after the first results
   (each family's test matrix used all three families' trading days). Both runs are kept and
   shown side by side in the README.
5. **Holdout A** (PRs #38 and this one). `qrf study pillar6-holdout` re-runs every trial on the
   full history, checks the development results have not moved, applies the registered
   selections and writes the results and the frozen holdout B selections.

## Results
Generated numbers: README, Pillar 6, "Real data" sections. Tables:
`reports/pillar6/development/` and `reports/pillar6/holdout/`. Public FRED data through
2026-12-09; the numbers reproduce with your own free key and will move as new data arrives.

**Development, trading half-years 1973 to 2019**
- No family passes the SPA test after allowing for the search (Holm p 0.42 for butterflies,
  1.00 for both FX families). StepM and BHY keep no trial. No best trial reaches a deflated
  Sharpe ratio of 0.95.
- 77% of trials beat cash before costs, 40% at the registered costs, 14% at three times the
  costs. 96% of butterfly trials are positive before costs and 25% after.
- The stop-loss lowers the butterfly family average's Sharpe ratio by 0.20 (Holm p 0.003) and
  makes no significant difference for FX.
- The expected answer stated in advance (few or none survive) holds.

**Holdout A, 2020-01-02 to 2026-12-09 (opened once)**
- With no survivors, each family took its best development trial: the 2-10-30 butterfly with
  the distance rule, AUD/CAD with the distance rule, and the FX screen with the static
  s-score at 1.25.
- None of the three has a 95% interval above zero. Sharpe ratios without the stop-loss:
  butterfly -0.10, AUD/CAD +0.48, FX screen -0.13. All three intervals include zero.
- Family averages: butterflies -4.42 (interval entirely below zero), FX short list -0.26,
  FX screen -0.43 (both intervals include zero).
- Stop-loss (H6) on the family averages: the butterfly difference is -0.45 with raw p 0.028,
  which becomes 0.084 after the registered Holm adjustment, so it is not significant. No
  difference for FX (the screen's stop never fired in the holdout).
- Holdout B is frozen with the same selections, using data after 2026-12-09, opened on or
  after 2027-12-01.

**Both holdout attempts, stated plainly.** The first attempt (2026-12-25, from `d19ffdb`)
stopped in the development re-check: four NOK/SEK Kalman trials differed from the committed
development Sharpe ratios by about 1.8e-8 against a 1e-9 tolerance. The full-history daily
returns had been computed in memory, but no holdout statistic was computed, printed or saved.
Data hashes, study code and package versions were unchanged; the gap reproduced on development
dates alone and in the checkout that made the committed results, so the likely cause is a
system maths library change. With the owner's approval, a dated Deviation raised the tolerance
to 1e-6, wrote every per-trial gap to `consistency_gaps.csv` and added a `STARTED` marker that
blocks any further run (PR #38). The second attempt, from `0357d42`, completed; its largest
development gap was again 1.8e-8 and four trials were over 1e-9.

## Limits
- The Treasury legs are par-bond indices built from constant-maturity yields, not traded bonds.
  The butterfly signals and the P&L come from the same fitted curve, so some gross butterfly
  profit may be fitting noise that no one could trade, and the cost model is a simple rule.
- The butterfly family average's holdout Sharpe ratio of -4.42 is very large in size. Costs are
  the likely main cause, given the development cost sweep, but the registered holdout output
  does not split gross from net, so this is not checked.
- FX uses daily noon fixings and monthly short rates; no intraday execution, no funding spread.
- The Lo (2002) intervals assume independent daily returns.
- Holdout A is about seven years and covers unusual rate conditions (near-zero rates from
  2020, then fast hikes from 2022), so it is one sample of a few regimes.

## What I would still flag
- The holdout consistency tolerance was loosened after a first attempt. The change was made
  before any holdout statistic existed and the per-trial gaps are on record, but a strict
  reader should know it happened.
- A gross-of-cost view of the holdout would help explain the butterfly loss, but it is not in
  the registered output and adding it now would be a new, unregistered statistic.
- The Kalman fit is sensitive at the 1e-8 level to the maths library. That is harmless here but
  means bit-for-bit reproduction across machines is not guaranteed.
