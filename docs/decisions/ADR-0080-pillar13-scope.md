# ADR-0080: Pillar 13 scope: regime models on public data

- **Date:** 2026-12-25
- **Status:** accepted (owner decisions of 2026-12-25, recorded with the coordinator)

## Context
The roadmap row for Pillar 13 lists hidden Markov models, Markov-switching regressions
(Hamilton 1989) and change-point detection. The data are the public series already in the
warehouse: 7 Treasury par-bond indices and 9 currencies (ADR-0017). Ang and Timmermann (2012)
review regime models in finance and find regimes show up mostly in volatility, not in mean
returns. Two traps shape the plan: smoothed probabilities and full-sample parameters both
leak the future, and a regime model fitted to pure GARCH data still finds "regimes", because
volatility clustering looks like switching.

## Options considered
**Models**
| Option | For | Against |
|---|---|---|
| Two-state Markov switching core, PELT for offline dating, Bayesian online change points for real time (chosen) | Covers the learning goals with the fewest moving parts | No persistence penalty, so filtered regimes can whipsaw |
| The above plus a statistical jump model (Nystrup et al. 2020, Shu et al. 2024) | Reported fewer whipsaws | Evidence is on equities only; one more model to tune and test |
| Markov switching only | Fastest | Drops change points, which the roadmap lists |

**Code**
| Option | For | Against |
|---|---|---|
| Own filter, smoother, EM and Viterbi, cross-checked against statsmodels `MarkovRegression` in tests (chosen) | The repo pattern (own core plus a library check, ADR-0010, ADR-0026); full control of refits and state labels; no new dependency | More code to test |
| statsmodels for everything | Least code | Expanding refits with a fixed label rule are awkward; the filter becomes a black box |
| hmmlearn | Familiar API | In limited maintenance |

PELT is our own code. `ruptures` (BSD-2) is used only as a test-time cross-check if the
coordinator adds it as a dev dependency.

**Real-data question**
| Option | For | Against |
|---|---|---|
| One pre-registered question: does a filtered two-state volatility regime improve a simple exposure rule over a volatility-threshold baseline and over Pillar 11 vol targeting, on the 16 series (chosen) | A strong, honest baseline; directly meets the roadmap's "done when" | A null result is likely |
| Descriptive only | Cheap and safe | No answer to the roadmap question |
| Monthly macro regimes (CPI, unemployment) | Interesting | Few switches, little power |

## Decision
1. Models: k-state Gaussian Markov switching in mean and variance, two states for the headline
   and three as a registered sensitivity; PELT and Bayesian online change points; a
   volatility-threshold regime as the simple baseline.
2. Real-time use: expanding window, refit every 21 days, states ordered by variance at every
   refit, decisions from filtered probabilities of parameters fitted on data up to that day.
3. Change points are descriptive only: they date breaks and are compared with known events,
   never traded.
4. Steps: 13.1 models and known answers, 13.2 change points and the baseline, 13.3 simulation
   study, 13.4 pre-registration (owner approval, coordinator tags `pillar13-preregistration`),
   13.5 real-data study judged with the Pillar 4 toolkit.

## Open point for the pre-registration
The approved decisions do not define the "simple exposure rule". The simulation study (13.3)
uses the proposal below, and the 13.4 draft puts it to the owner with the alternative; it is not
settled until the owner approves the pre-registration.
- Proposed: **regime-implied variance targeting.** The next-day variance forecast is
  $\sum_j P(s_{t+1}=j \mid \mathcal F_t)\,(\sigma_j^2 + \mu_j^2)$ from the filtered model, fed
  into the same `target_weights` rule as Pillar 11. This compares like with like against
  GARCH-t targeting.
- Alternative: a binary rule, full exposure when P(turbulent tomorrow) is below 0.5 and none
  otherwise, compared with a binary volatility-threshold rule.

**Settled 2026-12-25:** the owner approved the pre-registration with both pairs registered,
each regime rule tested only against its like-for-like baseline (regime targeting against
GARCH-t targeting, binary regime against binary threshold).

## Consequences
- Every method is checked on simulated data with known states first (ADR-0006).
- Pillars 2, 4, 6, 7 and 11 already used these series; the pre-registration says so.
- Regime probabilities are kept as dated, probabilistic outputs so Pillar 12 can score them.
