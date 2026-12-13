# ADR-0061: Volatility forecast conventions

- **Date:** 2026-12-12
- **Status:** accepted

## Context
Volatility forecasts are compared across nine models, three horizons and many series, and
then reused by the risk engine. Small choices (units, mean model, refit schedule, how EGARCH
is forecast) change the numbers, so they are fixed once here.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| Units | Daily log returns as decimals; an $h$-day forecast is the expected sum of squared returns over the next $h$ days | Annualised vol: hides the horizon, and a square root breaks the unbiasedness the losses need |
| Mean | Zero for every model | Constant mean: daily FX and bond means are tiny next to their noise and add estimation error |
| Estimation scale | `arch` fits on percent returns; reported $\omega$ converted back to decimals | Decimal returns: the optimiser struggles with variances near 1e-5 |
| Refit schedule | Every 21 trading days, expanding window by default, frozen parameters between refits | Daily refits: 21 times the cost for parameters that barely move |
| Failed refit | Keep the previous parameters, log a warning, mark it in the refit table | Crash: one bad window stops a whole study. Silent reuse: hides the problem |
| EGARCH beyond one day | Simulate with one fixed antithetic matrix of innovations per fitted model, shared by all origins (2,000 paths) | `arch`'s simulation: its draws depend on how many origins are forecast together, so cutting the sample changes earlier rows |
| GARCH and GJR beyond one day | Closed-form recursion | Simulation: slower and noisier for no gain |
| HAR | Direct OLS per horizon on squared returns with 1, 5 and 22 day means; negative forecasts floored at 1% of $h$ times the training mean, with a warning | Iterated daily HAR: compounds the noise of the daily equation. No floor: a negative variance breaks QLIKE |
| Baselines | EWMA lambda 0.94 started from the first 21 returns; 21-day mean of squared returns (ADR-0005) | Other windows: more trials for no prior reason |

## Consequences
- Every forecast row depends only on data up to its origin; a test checks this for all nine
  models and for the rolling forecaster.
- The risk engine (Pillar 9) can take any `VolatilityModel` and get forecasts in these units.
- Changing any of these needs a new ADR.
