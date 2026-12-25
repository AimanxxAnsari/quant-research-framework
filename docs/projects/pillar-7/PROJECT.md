# Pillar 7: carry, the forward-premium puzzle and momentum

## Question
On public data only (nine developed currencies against the dollar with their short rates, and
seven Treasury total-return indices), do the textbook carry and momentum premia show up after
costs, and does the forward-premium puzzle hold? Five tests, fixed in advance:

- **H1** FX carry: long the three highest-yielding currencies, short the three lowest.
- **H2** the Fama (1984) regression: is the slope of currency changes on the interest
  differential different from 1?
- **H3** Treasury carry and roll-down, duration-neutral, top three maturities against bottom
  three.
- **H4a** cross-sectional currency momentum, 12-1 months, top three against bottom three.
- **H4b** volatility-scaled time-series trend across all 16 series (Moskowitz, Ooi and
  Pedersen 2012).

## Why it matters
Carry and trend are the two factor families every macro and rates desk runs or hedges against.
Knowing what they earn on a small, liquid universe, with honest timing, costs and a correction
for testing five things at once, is more useful than a large backtest that was tuned until it
looked good.

## What was built
1. **`trend` package** (step 1, ADR-0030): rates as they were known at each decision (monthly
   OECD averages lagged a month), tercile, rank and equal-weight portfolios, EWMA volatility
   and volatility-scaled weights, curve carry and roll-down, the Fama regression with
   Newey-West and Driscoll-Kraay errors, and simulated carry, trend and curve markets. Every
   estimator was checked against a known answer before any real data (ADR-0006).
2. **Pre-registration** (step 2, tag `pillar7-preregistration`): one specification per test,
   taken from the papers with no tuning, Holm at 5% across all five, and a forward holdout from
   2027-01-01. Pillar 4's earlier use of the same data was disclosed up front.
3. **Studies** (steps 3 to 5): `qrf study pillar7-fx`, `pillar7-bonds` and `pillar7-momentum`
   run the strategies through the Pillar 4 weights engine (next-value fills, 1 bp FX, 2 bp
   Treasury indices, cash and currencies accruing their short rates). Clarifications were
   committed to the pre-registration before each real-data run.
4. **Write-up** (step 6): `qrf study pillar7` reads the five headline p-values from the saved
   results in `reports/pillar7/`, applies Holm's step-down adjustment
   (`studies/pillar7_holm.py`, reusing `validation.multiple_testing.holm`), saves
   `reports/pillar7/holm.csv` and regenerates the README section. It does not touch the
   warehouse, so the write-up can be rebuilt from a clean clone that has the committed results.
   The results and code were frozen at tag `pillar7-full-history` before this step.

## Results
Generated numbers: [README, Pillar 7](../../../README.md#pillar-7-carry-the-forward-premium-puzzle-and-momentum).
At the write-up (currencies and momentum data through 2026-10-01, when the OECD rates stop;
Treasury carry through 2026-12-09):

- **Three of five tests survive Holm:** H1, H2 and H4b. H3 and H4a do not.
- **H1, FX carry:** 3.2% a year, Sharpe 0.43, unadjusted p 0.012, Holm p 0.037. It survives,
  but with little margin, and it earned about the same before and after 2009. The dollar factor
  (long every currency) earned nothing after 2008.
- **H2, forward-premium puzzle:** pooled slope -0.22 (Driscoll-Kraay standard error 0.38),
  Holm p 0.006 against a slope of 1. Uncovered interest parity is rejected, as in almost every
  study since Fama. This is a fact about prices, not a separate trading result.
- **H3, Treasury carry:** a clear null, -0.04% a year on a portfolio with one year of duration
  in each leg, Holm p 0.70.
- **H4a, currency momentum:** null, 1.1% a year, Holm p 0.70, and negative after 2008. This
  matches Menkhoff et al. (2012), who find currency momentum mostly in small, illiquid
  currencies.
- **H4b, trend:** 8.1% a year, Sharpe 0.52, Holm p below 0.0001. It survives, but read it with
  the limits below: almost all of it came before 2009 (10.7% a year to 2008, 1.4% from 2009
  with t 0.46).

## Limits
- **Not a fresh test.** Pillar 4 had already run single-asset trend rules on most of these
  series and earned carry on every currency position. H4b is largely a replication on data
  that had been seen. The clean test is the forward holdout.
- **Forward rates are approximated** by interest differentials under covered interest parity,
  which has not held exactly since 2008 (Du, Tepper and Verdelhan 2018). H1, H2 and the
  currency legs of H4a and H4b rest on that approximation.
- **The H4b leverage cap binds at 757 of 766 decisions.** The registered 40% volatility target
  would have needed a median gross weight of about 8; the engine's limit of 4 scaled every
  position down. In practice H4b is a gross-4 portfolio with about three quarters of its gross
  weight in low-volatility Treasury indices, so it is mostly a bond trend strategy.
- **Small universe.** Nine developed currencies give a narrow spread between the top and bottom
  three, and seven Treasury maturities are highly correlated.
- **Monthly OECD rates** for seven currencies are averages, lagged a month, and they all stop on
  2026-10-01, so the currency tests lose the last two months.
- **The holdout opens not before 2029-01-01** (tag `pillar7-holdout-opened`). Twenty-four
  months gives little power, so it is read as a sign check, not a significance test.

## What I would still flag as a reviewer
- The H4b text in step 5 quoted a split at 2009/2010 from `momentum_meta.json`, which was not
  the registered one. The write-up now quotes the registered split at 2008-12-31 from
  `momentum.csv`; the meta keys `trend_return_to_2009` and `trend_return_from_2010` are still
  in the committed file but no longer used. They could be dropped on the next momentum run.
- The Holm table reads p-values that were saved with six significant figures. That changes
  nothing at the precision shown, but an exact re-run would compute Holm from full precision.
- The always-long comparison for H4b is exploratory. It suggests timing earned most of the
  return, but it was chosen after the result was seen and has no test attached.
- H1 survives Holm at 0.037. A small change in sample (for example one more year of data) could
  move it either way, which is part of why the holdout matters.
