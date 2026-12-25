# ADR-0050: Pillar 10 scope on public data

- **Date:** 2026-12-25
- **Status:** accepted (owner decisions of 2026-12-25)

## Context
The roadmap row for Pillar 10 asks "which allocation method survives out of sample?" and lists
mean-variance and its instability, covariance shrinkage, minimum variance, risk parity, HRP,
risk contributions, factor models, yield-curve PCA, Nelson-Siegel-Svensson and Vasicek and CIR
short-rate models. The original plan used an ETF universe and Fama-French factors. Neither is
available on public terms (ADR-0015): there are no public ETF prices, and the Kenneth French
Data Library carries only a copyright notice, no licence.

## Options considered
**Assets**
| Option | For | Against |
|---|---|---|
| 7 Treasury par-bond indices and 9 currencies, currencies as carry-inclusive excess returns, monthly rebalancing (chosen) | Only data we have; matches the Pillar 7 monthly calendar; the strong correlation between Treasuries is itself the lesson (minimum variance piles into the short end) | Two asset classes only |
| The Pillar 7 strategy sleeves as assets | Closer to a multi-strategy allocator | Few sleeves, built on the same data |
| Treasuries only | Cleanest | A one-asset-class answer |

**Methods**
| Option | For | Against |
|---|---|---|
| 1/N, inverse vol, minimum variance (sample, Ledoit-Wolf, OAS), shrunk mean-variance, equal risk contribution, HRP (chosen) | The plan's list; eight trials; 1/N is the benchmark DeMiguel, Garlappi and Uppal (2009) found hard to beat | No Black-Litterman |
| Add Black-Litterman and nonlinear shrinkage | Richer | More trials; Black-Litterman needs views we do not have |
| 1/N, minimum variance and HRP only | Fastest | Leaves out the shrinkage comparison |

**Code**
| Option | For | Against |
|---|---|---|
| Own implementations, cross-checked in tests against scikit-learn (and skfolio if the coordinator adds it as a dev dependency) (chosen) | No new runtime dependency; every method is short and visible | More code to test |
| skfolio at runtime | Least code | Core maths becomes a black box |

**Factors**: no Fama-French. Curve level, slope and curvature, and the FX dollar and carry
factors (Lustig, Roussanov and Verdelhan 2011), all built from our own data.

## Decision
- The allocation comparison uses the 7 Treasury indices and 9 currencies, monthly, with the
  eight methods above (`portfolio.allocators.standard_methods`).
- "Shrunk mean-variance" means Ledoit-Wolf covariance plus Jorion (1986) Bayes-Stein means, the
  shrinkage pair used by DeMiguel et al. (2009). Inverse vol, ERC and HRP use the sample
  covariance: HRP's claim is robustness to the sample covariance, so shrinking first would hide
  what it adds.
- Every method has a long-only fully invested version and, where it is defined, an
  unconstrained one. Which is the headline is fixed in the pre-registration (step 10.5).
- Steps: 10.1 covariance and allocators, 10.2 instability by simulation, 10.3 curve and
  short-rate models, 10.4 factors, 10.5 pre-registration, 10.6 real-data study. No real-data
  statistic before the pre-registration is merged and tagged.

## Consequences
- Each method counts as one trial in the real-data study and is judged with the Pillar 4
  toolkit.
- Nelson-Siegel-Svensson, Vasicek and CIR are built here, not in the pricing engine (see the
  curve ADR in step 10.3).
