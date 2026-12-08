# ADR-0023: estimating Schwartz-Smith with a Kalman filter

- **Date:** 2026-12-08
- **Status:** accepted

## Context
The two Schwartz-Smith factors are not observed; futures prices are linear in them in logs, so
the model is a linear Gaussian state-space model and the Kalman filter gives its exact
likelihood.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Frequency | Weekly, every 5th business day (chosen) | As in Schwartz and Smith; five times faster; little lost for slow parameters | Fewer observations for the fast factor |
| Frequency | Daily | All the data | Slower, and daily noise adds little for drifts |
| Contracts | Positions 1, 3, 6, 9, 12 (chosen) | Spans the curve; few enough to keep the filter cheap | Ignores the other seven |
| Start | Least-squares cross-section of the first date, wide prior (chosen) | No arbitrary state guess | The first date carries no likelihood |
| Standard errors | Inverse central-difference Hessian in original units (chosen) | Simple, standard | Numerical; can be unstable near bounds |
| Standard errors | Outer product of gradients or bootstrap | Robust to misspecification | Slower; the model is correctly specified here |

## Decision
`futures/kalman.py`: `panel`, `log_likelihood`, `fit`, `add_noise`. Parameters are optimised
with L-BFGS-B on logs (positive ones) and artanh (rho).

## Consequences
- The fit is judged against the simulation's true parameters (all within two standard errors).
- Drifts and risk premia stay imprecise on 15 years, which is a property of the problem, not a
  bug; results on any real data would need the same caveat.
