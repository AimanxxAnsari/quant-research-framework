# ADR-0052: Allocation instability simulation (step 10.2)

- **Date:** 2026-12-25
- **Status:** accepted

## Context
Before any real-data comparison, each allocation method's out-of-sample loss is measured on
markets where the truth is known (ADR-0006), following DeMiguel, Garlappi and Uppal (2009).
No real-data statistic may be used before the pre-registration is tagged, so the true
parameters cannot be estimated from the Treasury or currency series.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| True parameters | Written down by hand in `portfolio/simulate.py`: a similar-asset market (16 assets, vols 14% to 22%, Sharpe 0.25 to 0.45, correlation 0.6) and a bonds-and-currencies market (7 bond-like assets with vols 0.7% to 9% and correlations 0.9^abs(i - j), 9 currencies at 9% vol with correlation 0.5) | Calibrating to our data: a real-data statistic before the tag. One market only: the similar-asset market reproduces DeMiguel et al.; the second shows what changes when vols differ by an order of magnitude, as in our universe |
| Returns | i.i.d. multivariate normal, monthly | Fat tails or GARCH: a later sensitivity; the estimation-error lesson does not need them |
| Valuation | Each estimated portfolio valued with the true mean and covariance (Kan and Zhou 2007): true Sharpe ratio and certainty equivalent | Realised out-of-sample returns: adds noise that hides the estimation loss |
| Reference | True long-only maximum Sharpe portfolio; CE loss against the true long-only mean-variance portfolio at gamma = 5 | Unconstrained tangency: reported, but unreachable for long-only methods |
| Windows | 2, 5, 10, 20, 50, 100, 250 and 500 years; 200 windows each; all methods see the same window in a cell; seed per cell `[20261225, window, rep]` | Fewer, shorter windows: would not show where mean-variance catches up |
| Methods | The eight agreed methods plus plug-in sample mean-variance as the textbook reference; unconstrained versions of minimum variance and mean-variance as a sensitivity | Sample mean-variance as a real-data trial: it is not in the agreed list |
| Instability | Mean one-way turnover between consecutive independent windows | Weight standard deviation: harder to read as a trading cost |
| Optimiser failures | Caught (only `OptimisationError`), logged, counted and printed in the README | Dropping them silently or crashing a 30,000-optimisation grid |

## Consequences
- `qrf study pillar10` reproduces every number exactly from the seeds.
- A failure count above zero is visible in the README. The first full run found four SLSQP
  supports that failed the KKT check; the long-only solver now repairs the support with an
  active-set loop and the count is zero.
