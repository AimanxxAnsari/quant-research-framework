# Risk engine (Pillar 9)

Package: `src/quant_research/risk/`. Decisions: [ADR-0040](../decisions/ADR-0040-pillar9-scope.md)
(scope), [ADR-0041](../decisions/ADR-0041-risk-units-and-conventions.md) (units and conventions),
[ADR-0042](../decisions/ADR-0042-backtest-conventions.md) (backtests),
[ADR-0043](../decisions/ADR-0043-books-copulas-and-stress.md) (books, copulas, stress).

## Purpose
Forecast one-day Value at Risk (VaR) and Expected Shortfall (ES) for single FX and Treasury
series and for two books, backtest the forecasts with tests whose size and power we have
measured, and add copula, stress and reverse-stress tools for joint crashes.

## Steps
| Step | Content | Status |
|---|---|---|
| 9.1 | `RiskMeasure` interface, six measures, closed forms, GPD tails, known-answer tests | PR #40 |
| 9.2 | VaR and ES backtests; size and power on simulated GARCH-t data; `qrf study pillar9` | PR #44 (stacked on #40) |
| 9.3 | Books, d-dimensional copulas, stress windows, curve shocks, reverse stress, 10-day sensitivity | PR #48 (stacked on #44) |
| 9.4 | Pre-registration of the real-data study (owner approval) | approved by the owner 2026-12-25, PR #50, [PREREGISTRATION.md](../projects/pillar-9/PREREGISTRATION.md) |
| 9.5 | Simulated DQ, predictive laws for Z2, the real-data study run once (`qrf study pillar9-real`), README section | done, results in `reports/pillar9/real/` |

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
| `backtests.py` | `kupiec`, `christoffersen_independence`, `christoffersen_cc`, `dq_test`, `traffic_light`, `z2_stat`, `z2_null`, `z2_test`, `fz0_loss`, `fz0_compare`, `breach_summary` |
| `studies/pillar9_backtests.py` | size and power of every backtest on simulated GARCH-t markets |
| `copula.py` | `GaussianCopula`, `StudentTCopula` (d dimensions), fits, `nearest_correlation`, `joint_crash_probability` |
| `portfolio.py` | `book_returns`, `equal_risk_weights`, `risk_contributions`, `copula_book_risk`, `split_correlation`, `exceedance_correlation` |
| `stress.py` | `StressWindow`, `STRESS_WINDOWS`, `window_result`, `factor_sds`, `curve_shocks`, `bond_book_pnl`, `plausibility_radius`, `linear_reverse_stress`, `reverse_stress` |
| `horizon.py` | `simulate_h_day`, `sqrt_time_ratio` (10-day sensitivity) |
| `studies/pillar9_portfolio.py` | square-root-of-time, joint crashes, curve stress on simulated markets |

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

## Backtests (step 9.2, ADR-0042)
With hits $I_t = \mathbf{1}[r_t < -\mathrm{VaR}_t]$ and $p = 1 - a$:

$$\mathrm{LR}_{\mathrm{pof}} = -2\ln\frac{(1-p)^{n_0}p^{n_1}}{(1-\hat p)^{n_0}\hat p^{n_1}}, \qquad \mathrm{DQ} = \frac{\hat\beta' X'X \hat\beta}{p(1-p)} \sim \chi^2_{6},$$

where DQ regresses $I_t - p$ on a constant, $I_{t-1}-p, \dots, I_{t-4}-p$ and $\mathrm{VaR}_t$.
Christoffersen's independence test compares a first-order Markov chain with transition
probabilities $\pi_{01}, \pi_{11}$ against a single breach probability. Expected shortfall:

$$Z_2 = \sum_t \frac{r_t I_t}{T p\, \mathrm{ES}_t} + 1, \qquad L_{\mathrm{FZ0}}(y; v, e) = -\frac{\mathbf{1}[y \le v](v - y)}{p\, e} + \frac{v}{e} + \ln(-e) - 1,$$

with $v = -\mathrm{VaR}$, $e = -\mathrm{ES}$ at the same level. Z2's p-value comes from
simulating returns from each forecast's own predictive law. For a location-scale forecast
$\sigma_t z$ the statistic does not depend on $\sigma_t$, so one simulation per sample
length serves every path.

### Known answers (tested)
| Check | Expected |
|---|---|
| Kupiec | equals Pillar 5's `kupiec_pof` |
| Traffic light | green 0-4, yellow 5-9, red 10+ at 250 days and 99% |
| Christoffersen | hand-computed example; clustered hits rejected; no hits gives 0 |
| DQ | about 5% rejections on correct forecasts; rejects a forecast that ignores a volatility shift |
| Z2 | exactly 1 with no breaches; mean near 0 under the null; null invariant to the volatility path |
| FZ0 | expected loss lowest at the true VaR and ES; DM points to the better model |

## Books, copulas and stress (step 9.3, ADR-0043)
Book log return from asset log returns $r_i$ and fractions $w_i$:
$r_{\mathrm{book}} = \ln\big(1 + \sum_i w_i (e^{r_i} - 1)\big)$. Equal risk contributions solve
$w_i (\Sigma w)_i = w_j (\Sigma w)_j$ for all $i, j$ with $w > 0$, $\sum w = 1$.

The t copula density is the multivariate t density at $x_i = t_\nu^{-1}(u_i)$ divided by the
product of the univariate densities; its tail dependence is
$\lambda = 2\,t_{\nu+1}\big(-\sqrt{(\nu+1)(1-\rho)/(1+\rho)}\big)$.

Reverse stress: maximise the loss over $x'\Sigma^{-1}x \le k^2$. For a linear book with
return $w'x$ the answer is $x^* = -k\,\Sigma w / \sqrt{w'\Sigma w}$ with loss $k\sqrt{w'\Sigma w}$.

The 10-day variance under GARCH follows
$\mathrm{Var}_t(\sum_{k=1}^{h} r_{t+k}) = h\bar v + (\sigma_{t+1}^2 - \bar v)(1-p^h)/(1-p)$.

### Known answers (tested)
| Check | Expected |
|---|---|
| Book returns | equal the hand-computed simple-return sum; a 100% loss raises |
| Equal risk | inverse volatility for a diagonal covariance and for two assets; equal contributions in 3 dimensions |
| Copula densities | equal `multivariate_t` / `multivariate_normal` minus the margins to 1e-10; d = 2 equals `pairs/copula.py` |
| Copula samples and fits | Kendall's tau within 0.02 of $2\arcsin(\rho)/\pi$; fits recover R within 0.04 and nu within 1.5 |
| Joint crash | CDF value within 5% of a million-draw simulation; $q^3$ for an independent copula |
| MC book VaR | Gaussian copula with normal margins converges to the analytic normal VaR and ES (1%) |
| Exceedance correlation | below rho for the Gaussian, higher for a t(3) copula |
| Reverse stress | numeric search equals the linear closed form; a convex book does at least as badly as the linear point |
| 10-day | iid normal: ratio 1; GARCH: 10-day variance equals the closed form within 1% |

## Rejected alternatives
- Refactoring `var.py` into the new interface: Pillar 5's published numbers depend on it, and
  the new measures reproduce it exactly anyway.
- FHS residuals from all data up to each day: slightly fresher, but $O(n^2)$ and inconsistent
  with parameters that are frozen between refits.

## Real-data study (step 9.5)
- `risk/predictive.py` holds each forecast's own law for the Z2 null: normal (EWMA), unit-variance
  t with the refit block's nu (GARCH-t), a residual bootstrap (FHS), residuals with a GPD tail
  (GARCH-EVT), and the 250-day window (HS). The GARCH measures return the fit behind each block
  through `forecast_with_laws`; `forecast` is unchanged.
- `backtests.dq_test_simulated` gives the registered H2 p-value from iid Bernoulli hit
  sequences regressed on the realised VaR path; `dq_stats` uses a pseudo-inverse so a sequence
  with no hits stays defined.
- `horizon.garch_h_day_sums` runs the 10-day recursion with any innovation law and allows a
  fitted persistence of 1 or more (it only runs 10 steps).
- The study driver isolates each portfolio in its own process, writes each finished job to a
  staging folder at once, and refuses to apply Holm or compose the README unless all four
  families are complete (90, 90, 90, 72); otherwise it exits non-zero with the tables saved.
- Details the pre-registration left open (book calendar, refit timing, trend-book start, 2008
  split, the 30-year yield in the curve PCA) are fixed in the docstring of
  `studies/pillar9_real_data.py`, committed before the run.
