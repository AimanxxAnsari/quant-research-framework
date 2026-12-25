# ADR-0041: Risk units and conventions

- **Date:** 2026-12-25
- **Status:** accepted

## Context
Pillar 9 reuses Pillar 5's `risk/var.py` and Pillar 11's volatility models. Small differences
in units (log or simple returns, sign of a loss, which day a forecast is for) would make VaR
numbers quietly wrong, so they are fixed once here and in `risk/base.py`.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| Return units, single series | Daily log returns as decimals, zero mean, exactly as ADR-0061 | Percent: only `arch` fits in percent, inside `vol`; its outputs are already decimals. (The Pillar 9 brief said Pillar 11 forecasts are in percent; ADR-0061 and `FittedGarch.params` show they are decimals.) |
| Return units, books | Positions combine through simple returns, R = sum_i w_i expm1(r_i), and the book's log return is log1p(R) | Adding log returns across assets: wrong for a portfolio, and the error grows exactly in stress |
| Sign | VaR and ES are positive loss thresholds; a breach on day t is r_t < -VaR_t (same as Pillar 5) | Negative quantiles: the FZ0 loss uses them, so the conversion is done once inside the backtest code |
| Levels | Confidence levels: 99% VaR and 97.5% ES, plus 97.5% VaR, from every measure | Tail probabilities (1%): mixing the two conventions is a classic sign bug |
| Timing | A forecast for target day t uses returns up to t - 1; `forecast(returns, start)` has one row per day start .. n - 1 | Origin-indexed rows (as in `vol`): fine for variance, but every backtest would then need a shift |
| Refits | Every 21 days on an expanding window, frozen in between; a failed refit keeps the previous fit and is recorded, a failed first refit leaves its block empty (NaN) | Daily refits: 21 times the cost. Crashing: one bad window would stop a whole study |
| Empirical VaR and ES | VaR is minus the linearly interpolated quantile (as `numpy.quantile` and Pillar 5); ES is minus the mean of returns at or below -VaR | Order-statistic ES: differs by a fraction of an observation and would not match Pillar 5's VaR |
| Student-t | Innovations scaled to unit variance, z = t_nu sqrt((nu - 2)/nu), as in `vol` | Raw t quantiles: overstate VaR by the factor sqrt(nu / (nu - 2)) |
| GPD tail | Fitted to the largest 10% of standardised losses (McNeil and Frey 2000 used 100 of 1,000); ES needs xi < 1, otherwise the fit is treated as failed | Fixed threshold in return units: not comparable across series |
| Horizon | 1 day; a 10-day number is a sensitivity only (Pillar 9.3 onwards) | |

## Consequences
- Every measure returns a `RiskForecast` with `var99`, `var975` and `es975` in the same units.
- A wrong sign or a one-day shift shows up in the known-answer tests: the GARCH-t breach rate
  on simulated data, and the standardised residuals matching the true shocks.
- Changing any of these needs a new ADR.
