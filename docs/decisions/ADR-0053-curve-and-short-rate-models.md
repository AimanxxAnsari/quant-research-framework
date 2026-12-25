# ADR-0053: Nelson-Siegel-Svensson, Vasicek and CIR live in this repo

- **Date:** 2026-12-25
- **Status:** accepted (owner decision of 2026-12-25)

## Context
The plan lists Nelson-Siegel-Svensson curve fits and Vasicek and CIR short-rate models under
both this repo (Pillar 10) and quant-pricing-engine (S4 rates, which built curves, swaps,
caps, swaptions and Hull-White, and left these models for Pillar 10). They should be built
once. The Treasury curve history and the study tooling are here.

## Options considered
| Option | For | Against |
|---|---|---|
| Here, in Pillar 10, on the Treasury par curve (chosen) | Curve data, warehouse and study tooling already here; one implementation | The pricing engine has to link out for them |
| In the pricing engine next to Hull-White | Fits the pricing story | The engine would need its own Treasury history and study tooling |
| Both | Each repo self-contained | Two copies to keep in step |

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| Curve conventions | GSW's: maturities in years, zero yields in percent continuously compounded, decay times tau (not lambda), par yields coupon-equivalent with semiannual coupons; par maturities of half a year or less pay once | Mixed conventions per function: invites unit errors |
| Fits | Fixed-decay OLS (Diebold and Li lambda 0.0609 a month, tau = 1.37 years); full Nelson-Siegel and Svensson by profiling the taus (grid, then Nelder-Mead) with OLS betas; tau_2 >= 1.1 tau_1 | Joint nonlinear fit of all six parameters from one start: lands in local minima; no tau ordering: the two humps can swap |
| Par quotes | The Treasury par curve is fitted as par bonds priced off the Svensson discount curve (nonlinear least squares), not as if par yields were zero yields | Treating par yields as zeros: biased at the long end (a test shows the gap) |
| Known answer | GSW published parameters rebuild their published zero and par yields to 5e-4 percentage points on three dates, including the poorly identified end of 2008 | Comparing our fit to GSW's fit: different inputs (GSW fits off-the-run coupon bonds), so gaps are not fit errors |
| Curve PCA | `pairs.pca.fit_curve_pca` reused; scores are demeaned yields times loadings | A second PCA implementation |
| Vasicek | Exact simulation and exact conditional MLE (OLS on the AR(1) transition) | Euler discretisation: a bias to manage for no gain |
| CIR | Exact simulation from the non-central chi-square; exact MLE with a log density built on the scaled Bessel function `ive`; Feller condition checked and a warning logged if broken | `scipy.stats.ncx2.logpdf`: underflows at large noncentrality; Euler MLE: biased |
| Bond prices | Closed forms with the same parameters read as risk-neutral; Monte Carlo cross-check in tests | Estimating a market price of risk: needs a bond-price calibration that is out of scope |
| Data | Real-data fits wait for the Pillar 10 pre-registration; GSW enters only as a test fixture of published parameters (public domain with citation). A GSW collector, if wanted for the real-data comparison, is a coordinator change | Adding the collector in this PR: shared config is the coordinator's |

## Consequences
- The pricing engine's rates write-up should link here for Nelson-Siegel-Svensson, Vasicek and
  CIR, with a matching decision record on its side (coordinator or owner, separate repo).
- Real-data curve results (Treasury par curve from 1993-10-01 on tenors present every day, no
  30-year) come with step 10.6.
