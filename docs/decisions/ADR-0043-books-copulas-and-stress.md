# ADR-0043: Books, copulas and stress tools

- **Date:** 2026-12-25
- **Status:** accepted

## Context
ADR-0040 settled what to build: two books plus single series, own d-dimensional copulas,
historical, hypothetical and reverse stress, and a 10-day sensitivity. This ADR records how
each piece works, so the pre-registration (step 9.4) can refer to fixed definitions.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| Book returns | Fixed fractions of book value; R = sum w_i expm1(r_i), book log return ln(1 + R); a loss of 100% or more raises | Summing log returns: wrong across assets and worst in a crash |
| Equal-risk book | Equal risk contributions w_i (Sigma w)_i, long only, weights summing to one, by cyclical coordinate descent | Inverse volatility: ignores correlation (it is the ERC answer only for two assets or a diagonal Sigma) |
| Copulas | Own Gaussian and t copulas in `risk/copula.py`; correlation of normal scores (Gaussian) or sin(pi tau / 2) from Kendall's tau (t), nu by profile likelihood; a non positive definite tau matrix is repaired by eigenvalue clipping with a warning | `copulae` at run time (ADR-0040). Joint maximum likelihood over R and nu: slow in 16 dimensions and unstable |
| Joint-crash probability | Multivariate normal and t CDFs (Genz), Monte Carlo as a check | Monte Carlo only: zero counts at low correlation |
| Copula test check | Densities equal the scipy multivariate density minus the margins; d = 2 equals `pairs/copula.py` | `copulae` cross-check: not a dependency; can be added by the coordinator later |
| Stressed correlation | Calm against stressed days (a mask), plus Longin-Solnik exceedance correlation | Rolling correlation only: no tail view |
| Historical windows | Dates only in `risk/stress.py`: 1994 bond rout, 2008 crisis, March 2020, 2022 rates shock; final dates fixed in the pre-registration | Windows picked after seeing losses: hindsight |
| Curve shocks | Move a PCA factor (level, slope, curvature from `pairs.pca.fit_curve_pca`) by k daily sds times sqrt(h); bond P&L -D dy + C dy^2 / 2 with par-bond durations | Hand-picked parallel shifts: no link to how the curve actually moves |
| Reverse stress | Worst loss inside x' Sigma^{-1} x <= k^2, k^2 the 99% chi-square quantile; closed form for linear books; otherwise BFGS over directions on the boundary (whitened coordinates), valid when the loss grows along every ray (linear or positively convex books) | Search over hand-picked scenarios: misses the worst plausible one. SLSQP with the constraint: badly scaled in raw coordinates and, even whitened, stopped with a line-search error on Linux CI |
| 10-day horizon | Simulate the GARCH recursion forward 10 days from today's variance; compare with sqrt(10) x 1-day | Overlapping 10-day backtests as the headline: about 25 independent observations a year |

## Consequences
- The simulated results (README Pillar 9 section) show the square-root-of-time rule failing
  in both directions, depending on the starting volatility and the shock distribution.
- The real-data books use these definitions unchanged unless a new ADR says otherwise.
