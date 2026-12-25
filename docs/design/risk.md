# Risk engine (Pillar 9)

Package: `src/quant_research/risk/`. Decisions: [ADR-0040](../decisions/ADR-0040-pillar9-scope.md)
(scope), [ADR-0041](../decisions/ADR-0041-risk-units-and-conventions.md) (units and conventions).

## Purpose
Forecast one-day Value at Risk (VaR) and Expected Shortfall (ES) for single FX and Treasury
series and for two books, backtest the forecasts with tests whose size and power we have
measured, and add copula, stress and reverse-stress tools for joint crashes.

## Steps
| Step | Content | Status |
|---|---|---|
| 9.1 | `RiskMeasure` interface, six measures, closed forms, GPD tails, known-answer tests | open PR |
| 9.2 | VaR and ES backtests; size and power on simulated GARCH-t data | planned |
| 9.3 | Books, d-dimensional copulas, stress windows, curve shocks, reverse stress; `qrf study pillar9` | planned |
| 9.4 | Pre-registration of the real-data study (owner approval) | planned |
| 9.5 | Real-data study and README section | planned |

## Units and timing
Daily log returns as decimals, zero mean (ADR-0061). VaR and ES are positive losses. For a
confidence level $a$ and the return $r_t$ of target day $t$,

$$P_{t-1}\big(r_t < -\mathrm{VaR}_{a,t}\big) = 1 - a, \qquad \mathrm{ES}_{a,t} = -\mathbb{E}_{t-1}\big[r_t \mid r_t \le -\mathrm{VaR}_{a,t}\big].$$

Every measure reports $\mathrm{VaR}_{0.99}$, $\mathrm{VaR}_{0.975}$ and $\mathrm{ES}_{0.975}$.
Row $i$ of `forecast(returns, start)` is target day `start + i` and uses `returns[:start + i]`.

## Modules
| Module | Contents |
|---|---|
| `var.py` | Pillar 5's functions, unchanged (golden-hash test) |
| `base.py` | Conventions, `RiskMeasure` protocol, `RiskForecast`, `RefitRecord`, `RiskModelError` |
| `closed_form.py` | Normal and unit-variance t VaR and ES; sample VaR and ES |
| `evt.py` | `fit_gpd_tail`, `GpdTail` (peaks over threshold) |
| `measures.py` | `HistoricalSimulation`, `EwmaNormal`, `GarchParametric`, `FilteredHistorical`, `GarchEvt`, `MonteCarloGarch` |

## Measures
All GARCH-based measures write $r_t = \sigma_t z_t$ with $\sigma_t$ from a `vol.Garch` model
(GARCH-t by default) and differ only in the law of $z$:

| Measure | $\mathrm{VaR}_{a,t}$ | Law of $z$ |
|---|---|---|
| Historical simulation | $-\hat q_{1-a}(r_{t-250}, \dots, r_{t-1})$ | none, raw returns |
| EWMA normal | $\Phi^{-1}(a)\,\hat\sigma_t$, $\hat\sigma_t^2 = \lambda\hat\sigma_{t-1}^2 + (1-\lambda) r_{t-1}^2$ | normal |
| GARCH parametric | $\sigma_t\, s\, t_\nu^{-1}(a)$, $s = \sqrt{(\nu-2)/\nu}$ | fitted t |
| FHS | $-\sigma_t\, \hat q_{1-a}(\hat z)$ | empirical, training residuals |
| GARCH-EVT | $\sigma_t\, \mathrm{VaR}^{\mathrm{GPD}}_a(-\hat z)$ | GPD above the 90% quantile of losses |
| Monte Carlo | $-\sigma_t\, \hat q_{1-a}(z^{\mathrm{sim}})$ | draws from the fitted law, fixed seed |

Closed forms used throughout ($\phi$, $\Phi$ normal; $f_\nu$, $t_\nu$ Student-t, $q = t_\nu^{-1}(a)$):

$$\mathrm{ES}^{N}_a = \frac{\phi(\Phi^{-1}(a))}{1-a}, \qquad \mathrm{ES}^{t}_a = s\,\frac{f_\nu(q)}{1-a}\,\frac{\nu + q^2}{\nu - 1}.$$

GPD tail (McNeil and Frey 2000): with threshold $u$, $N_u$ of $n$ losses above it and $p = 1-a$,

$$\mathrm{VaR}_a = u + \frac{\beta}{\xi}\Big[\Big(\frac{n p}{N_u}\Big)^{-\xi} - 1\Big], \qquad \mathrm{ES}_a = \frac{\mathrm{VaR}_a + \beta - \xi u}{1 - \xi}\quad(\xi < 1).$$

## Refit schedule
Refit every 21 days on an expanding window (ADR-0041, same as Pillar 11). Each refit fits the
GARCH model on the returns before the block, computes the training residuals
$\hat z_s = r_s / \hat\sigma_s$ and freezes both the parameters and the residual quantiles for
the block. A failed refit keeps the previous fit, logs a warning and is recorded in
`RiskForecast.refits`; a failed first refit leaves its block empty.

## Known answers (tested)
| Check | Expected |
|---|---|
| Normal closed forms | $\mathrm{VaR}_{0.99} = 2.3263$, $\mathrm{ES}_{0.975} = 2.3378$ |
| t ES | equals numerical integration of the tail to 1e-8; tends to the normal as $\nu \to \infty$ |
| Monte Carlo VaR on normal draws | error falls with $n$; below 0.005 sd at a million draws |
| GPD on Pareto tails ($\alpha = 3, 4$) | $\xi$ within 0.03 of $1/\alpha$; VaR and ES at 99.9% within 3% and 5% of the truth |
| GPD on normal tails | slightly negative $\xi$ (slow approach to the Gumbel limit); VaR at 99.9% within 2% |
| Historical and EWMA | identical to Pillar 5's `historical_var` and `ewma_normal_var` |
| Residual alignment | with the true GARCH parameters, $\hat z$ equals the true shocks to 1e-6 |
| No look-ahead | cutting the series never changes an earlier forecast (all six measures) |
| GARCH-t breach rate on simulated GARCH-t | Kupiec p-value above 1% over 2,000 days |
| Monte Carlo vs parametric | within 1.5% at 400,000 draws |
| Bad input | NaNs, too little history, levels outside (0.5, 1), $\nu \le 2$, $\xi \ge 1$ all raise |

## Rejected alternatives
- Refactoring `var.py` into the new interface: Pillar 5's published numbers depend on it, and
  the new measures reproduce it exactly anyway.
- FHS residuals from all data up to each day: slightly fresher, but $O(n^2)$ and inconsistent
  with parameters that are frozen between refits.
