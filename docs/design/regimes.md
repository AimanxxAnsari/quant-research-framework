# Regime models (Pillar 13)

Package: `src/quant_research/regimes/`. Decisions: [ADR-0080](../decisions/ADR-0080-pillar13-scope.md)
(scope), [ADR-0081](../decisions/ADR-0081-regime-conventions.md) (conventions),
[ADR-0082](../decisions/ADR-0082-change-points-and-baseline.md) (change points and baseline).

## Purpose
Find volatility regimes in daily Treasury and FX returns, in a way that could be used in real
time, and test whether they add anything over simpler volatility rules. Every method is first
checked on simulated data with known states.

## Steps
| Step | Content | Status |
|---|---|---|
| 13.1 | Markov-switching model: Hamilton filter, Kim smoother, EM, Viterbi; real-time refits; known-answer tests and statsmodels cross-check | done |
| 13.2 | PELT, Bayesian online change points, the volatility-threshold baseline | done |
| 13.3 | Simulation study, `qrf study pillar13` | done |
| 13.4 | [Pre-registration](../projects/pillar-13/PREREGISTRATION.md) of the real-data question | done, tagged `pillar13-preregistration` |
| 13.5 | Real-data study `qrf study pillar13-real`, frozen forward holdout `qrf study pillar13-holdout`, README section | in review |

## Modules
| Module | Contents |
|---|---|
| `base.py` | `RegimeEstimationError`, input checks, `log_safe` |
| `markov.py` | `MarkovSwitchingParams` (frozen, validated, `sorted_by_variance`), `hamilton_filter`, `kim_smoother`, `viterbi` |
| `em.py` | `EMConfig`, `fit_markov_switching` (multi-start or warm start), `MarkovSwitchingFit` with BIC |
| `realtime.py` | `RefitSpec`, `realtime_probabilities`: expanding refits every 21 days, filtered and next-day probabilities, refit table |
| `evaluate.py` | `switches`, `detection_delays`, `accuracy`, `event_average` for scoring against known states; `score_alarms` for change points |
| `changepoints.py` | `pelt` (and `optimal_partitioning`, its unpruned reference), `bocpd` with alarms |
| `threshold.py` | `vol_threshold`: EWMA volatility above its expanding median |
| `simulate.py` | `piecewise_normal`: segments with known change days |

The real-data study lives in `studies/`: `pillar13_real_data.py` (registered constants, the tag
guard, returns stopped before the holdout), `pillar13_real_run.py` (one series: models, rules,
tests, change points, the dated forecast table), `pillar13_real.py` (all series, Holm, trial
log, holdout freeze), `pillar13_real_report.py` (README block and charts) and
`pillar13_holdout.py` (the once-only holdout, which refuses before 2029-12-01, without the
frozen file, or after an `OPENED` marker exists).

**Undefined measures.** A rule out of the market for a whole window has constant returns, so
its Sharpe ratio does not exist. Such a comparison is recorded as not computable and counts as
p = 1 in the Holm family (owner's decision, 2026-12-26, in the pre-registration's Deviations).

## Change points and the baseline
**PELT** minimises $\sum_{\text{segments}} n_s \ln \hat\sigma_s^2 + \beta \cdot (\text{changes})$ with
$\beta = 3 \ln T$, pruning any candidate start $s$ with $F(s) + C(s, t) > F(t)$; this is exact
for this cost.

**BOCPD** keeps the run-length posterior $p(r_t \mid r_{1:t})$. With hazard $H$ and the Student-t
predictive $\pi_t^{(r)}$ of a Normal-Gamma segment:

$$p(r_t = r + 1, x_{1:t}) = p(r_{t-1} = r, x_{1:t-1})\, \pi_t^{(r)} (1 - H), \qquad p(r_t = 0, x_{1:t}) = \sum_r p(r_{t-1} = r, x_{1:t-1})\, \pi_t^{(r)} H.$$

An alarm is raised when the most probable run length drops (ADR-0082).

**Volatility threshold:** turbulent on day $t$ when $f_t > \operatorname{median}(f_1, \dots, f_t)$,
with $f_t$ the EWMA forecast of day $t+1$'s variance.

## Simulation study (13.3)
`studies/pillar13_sim.py` runs four markets with fixed seeds (40 paths of 3,000 days each):
the Pillar 5 regime generator, the same chain with equal means (only volatility switches),
GARCH(1,1)-t with no regimes, and constant-volatility normal returns. On each path the
two-state model is refitted every 21 days from day 1,000, and six rules are run on the
out-of-sample days: buy and hold, regime targeting, GARCH-t targeting, EWMA targeting, binary
regime and binary threshold (definitions in the module docstring and ADR-0080). Paths run in
parallel processes; each path's seed fixes its result, so the output does not depend on the
number of workers. `studies/pillar13.py` writes `reports/pillar13/sim_*.csv`, two charts and
the README section.

## Three probabilities, and which one a decision may use
| Probability | Information | Use |
|---|---|---|
| predicted $\xi_{t\mid t-1}$ | returns up to $t-1$ | the forecast for day $t$ made at the close of $t-1$ |
| filtered $\xi_{t\mid t}$ | returns up to $t$ | real-time state, only with parameters fitted up to $t$ |
| smoothed $\xi_{t\mid T}$ | the whole sample | description and dating only |

## Known answers (tested)
| Check | Expected |
|---|---|
| Filter and smoother at the true parameters vs statsmodels `MarkovRegression` | log-likelihood to 1e-8, probabilities to 1e-10 |
| One state | log-likelihood equals the normal likelihood |
| 200,000 days | finite log-likelihood, probabilities sum to one |
| Cutting the sample after day t | filtered probability at t unchanged; also for the real-time refit runner |
| Smoother | equals the filter on the last day; expected moves out of each state equal time spent there |
| Accuracy on 10,000 days of `regime_switching` | filtered above 90%, smoothed at least a point higher; Viterbi agrees with the smoothed argmax on 97% of days |
| Detection delay, calm to turbulent | filtered median between 0.5 and 10 days; smoothed mean lower |
| EM on 10,000 days | sigmas within 5%, staying probabilities within 0.01, means within 4 standard errors; likelihood never falls between iterations |
| Labels | the same fit from a start with the states swapped |
| EM vs statsmodels MLE (fitted on percent returns) | sigmas within 1%, staying probabilities within 0.002, log-likelihood within 3 (the first-day convention differs) |
| Pure normal data | BIC prefers one state |
| PELT vs unpruned optimal partitioning | identical change days (five seeds, two settings) |
| PELT on three-segment volatility changes | every change found within 30 days, no false ones, median error at most 5 days |
| PELT on 2,000 days of pure noise | at most one change across ten samples |
| BOCPD with a near-zero hazard | predictive equals the closed-form Normal-Gamma Student t to 1e-9 |
| BOCPD, cutting the sample after day t | run length, predictive and alarms up to t unchanged |
| BOCPD on volatility changes | at least 90% detected, median delay at most 20 days, fewer than 3 false alarms per 1,000 days |
| BOCPD on pure noise | fewer than 2 false alarms per 1,000 days |
| Volatility threshold | equals the Pillar 11 EWMA, no look-ahead, flags a tripling of volatility |
