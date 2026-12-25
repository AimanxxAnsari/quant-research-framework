# Pillar 10: portfolio construction, curve models and factors

## Question
On public bond and currency data, does any estimated allocation method beat simply holding
equal weights (1/N) once estimation error and costs are counted? Along the way: build the
standard allocators, curve models and factors from our own code, each checked against known
answers.

## Why it matters
Every multi-asset desk has to turn forecasts and covariances into weights. DeMiguel, Garlappi
and Uppal (2009) found that none of 14 optimised portfolios reliably beat 1/N on equity data.
Their result is often quoted for every asset class. Bonds and currencies are different:
volatilities differ by more than ten times, so 1/N is a much weaker benchmark there. This
pillar measures how much estimated allocations lose by simulation, then pre-registers one
real-data comparison and reports it as it came out.

## What was built
Design: [portfolio.md](../../design/portfolio.md). Decisions: ADR-0050 (scope), ADR-0051
(conventions), ADR-0052 (simulation design), ADR-0053 (curve and short-rate models), ADR-0054
(factor definitions).

1. **Allocators** (step 10.1, PR #39). Sample, EWMA, Ledoit-Wolf and OAS covariances with PSD
   checks (shrinkage equal to scikit-learn); 1/N, inverse volatility, minimum variance,
   mean-variance with Bayes-Stein means, equal risk contribution and HRP, behind one
   `Allocator` interface, with closed-form and published-code known answers.
2. **Instability by simulation** (step 10.2, PR #46). The DeMiguel et al. design on two
   hand-specified 16-asset markets, weights valued with the true parameters.
3. **Curves and short rates** (step 10.3, PR #49). Nelson-Siegel and Svensson fits (fixed
   decay and full nonlinear, zero and par yields), a known-answer test rebuilding published
   GSW yields from published parameters, curve PCA, and Vasicek and CIR exact maximum
   likelihood and simulation with parameter recovery.
4. **Factors** (step 10.4, PR #51). Curve level, slope and curvature, FX dollar and carry
   factors, factor exposures with Newey-West errors.
5. **Pre-registration** (step 10.5, PR #52), approved by the owner and tagged
   `pillar10-preregistration` before any real-data statistic:
   [PREREGISTRATION.md](PREREGISTRATION.md).
6. **Real-data study** (step 10.6). `qrf study pillar10-real`: eight long-only methods on nine
   currencies and seven Treasury par-bond indices, monthly, 60-month rolling estimation,
   Pillar 4 engine with Pillar 7 costs; H1 to H3, exploratory sensitivities, the descriptive
   curve, short-rate and factor parts, and a frozen forward holdout
   (`reports/pillar10/real/holdout_frozen.json`, opened once by `qrf study pillar10-holdout`,
   not before 2029-01-01).

## Results
Generated numbers: [README, Pillar 10](../../../README.md). Tables: `reports/pillar10/`
(simulation) and `reports/pillar10/real/` (real data). The real-data headline came from one
run of commit `9a972ea`; that run stopped in the descriptive curve fits, and a second run from
`6b3a4e9` computed only the descriptive part, reusing the committed headline files (dated
deviation in the pre-registration; `manifest.json`). Data through 2026-10-01 for the
allocation market (the OECD monthly rates end there), 2026-12-03 for the par curve and
2026-12 for the 3-month yield. The real-data results reproduce with your own free FRED key and
will move as new data arrives; the simulation reproduces exactly.

**Simulation (step 10.2).** With similar assets, sample mean-variance needs about 50 years of
monthly data to beat 1/N and stay ahead; shrunk mean-variance about 250. On a bonds and
currencies market 1/N is weak: every risk-based method beats it in every simulated 10-year
window.

**Real data, H1** (`h1.csv`, 543 months from 1981-06 to 2026-08). No method beats 1/N after
Holm. Differences in annual net Sharpe against 1/N (0.28): inverse vol +0.03, ERC +0.01,
HRP -0.02, the three minimum-variance versions -0.10 to -0.11, shrunk mean-variance -0.29.
Only shrunk mean-variance has an unadjusted p below 0.05 (0.016, a loss), and that does not
survive Holm (0.115).

**H2** (`h2_h3.json`). The best method is inverse vol (net Sharpe 0.31). The eight methods are
so correlated that they count as 1.4 effective trials, so its deflated Sharpe ratio is 0.98,
above the 0.95 line. That means its Sharpe ratio is above zero after the deflation, not that
it beats 1/N.

**H3.** The probability of backtest overfitting from picking the in-sample best is 0.54, so
choosing the in-sample winner is about a coin flip out of sample.

**The stated expectations.** Minimum variance and HRP were expected to beat 1/N, as in the
simulation. They did not: both have lower Sharpe ratios, not significantly. Minimum variance
did concentrate in the 2-year index (83% on average), and shrunk mean-variance did trade most
(3.6 times NAV a year). Every method did better before 2009 than after.

**Exploratory, no tests.** With a 120-month window every method has a higher Sharpe than 1/N
(none with unadjusted p below 0.05), because the sample starts five years later and 1/N
earns less in it. So the sign of the comparison depends on the window, which is why the
forward holdout is the real test. The descriptive parts: Svensson fits to the par curve have
a median error of 1.5 bp but failed to converge on 533 of 8,294 days; the first three PCA
factors explain 78.5%, 12.4% and 4.9% of daily changes; Vasicek and CIR fit the 3-month yield
with half-lives of 3.1 and 6.1 years; the five factors explain 89% of the monthly variance
of the Pillar 7 FX carry strategy, almost all through our carry factor (beta 0.95). The GSW
comparison was skipped because there is no GSW collector.

## What is still open
- The forward holdout (from 2027-01-01, opened once, not before 2029-01-01).
- The Svensson fit fails on 6% of days. A check on 1998 (49 failures) found every one is the
  Nelder-Mead starting fit hitting its iteration limit, not the par-yield fit itself. Raising
  the limit or starting from the previous day's fit would likely fix it; not done, since
  changing it now would be a second descriptive run.
- A GSW collector would allow the planned comparison with the Federal Reserve curve.
