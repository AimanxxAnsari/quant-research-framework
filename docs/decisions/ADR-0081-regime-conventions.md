# ADR-0081: Regime model conventions

- **Date:** 2026-12-25
- **Status:** accepted

## Context
Regime probabilities are compared across models, refits and series, then used by an exposure
rule and later scored by Pillar 12. Small choices (labels, initial state, which probability is
allowed in a decision, how detection is timed) change the numbers, so they are fixed once here.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| Units | Daily log returns as decimals; state means and sigmas per day | Percent returns: the recursions do not care, and decimals match Pillar 11 |
| Transition matrix | Row-stochastic, `P[i, j] = P(s_t = j \| s_{t-1} = i)` | statsmodels' column convention: tests convert explicitly |
| Numerics | Every recursion on natural logs; sums as `m + log(sum(exp(a - m)))` | Scaled probabilities: also stable, but the owner asked for log space and the speed difference is small |
| State labels | Sorted by variance, lowest first, after every fit and refit (state 0 = calm) | Sorting by mean: means are buried in noise, so labels would swap between refits (Stephens 2000) |
| First-day distribution | Stationary distribution of `P` when filtering with given parameters; estimated freely (`gamma_0`) inside EM | Stationary inside EM: the M-step loses its closed form and the likelihood can fall between iterations. The two differ by one day's likelihood |
| Variance floor | 0.1% of the sample variance; a state with fewer than 5 expected days is a failed fit | No floor: the likelihood is unbounded when a state collapses onto a few days |
| EM starts | Cold fit: one start from days ranked by absolute return plus 2 seeded random starts (seed 2026), best likelihood kept; warm refits start from the previous parameters, capped at 50 iterations | One start: local optima. Cold starts at every refit: about ten times slower and labels jump |
| Convergence | Relative change in log-likelihood below 1e-9 | Parameter change: scale-dependent |
| Probability used in decisions | Filtered, from parameters fitted on data up to the same day (expanding window, refit every 21 days, as ADR-0061) | Smoothed: uses later returns. Filtered with full-sample parameters: leaks the future through the parameters |
| Next-day forecast | `P(s_{t+1} \| F_t)` = filtered at t times `P` | Filtered at t used as tomorrow's state: ignores the chance of a switch overnight |
| Failed refit | Keep the previous parameters, log a warning, mark it in the refit table | Crash or silent reuse, as in ADR-0061 |
| Switch and detection delay | A switch is a day with `s_t != s_{t-1}` whose new spell lasts at least 10 days. Delay = smallest `d >= 0` with probability of the new state above 0.5 on day `t + d`, within the spell; otherwise missed. Reported separately for calm-to-turbulent and turbulent-to-calm | One pooled number: the two directions behave differently (a big day reveals turbulence quickly, calm takes longer to confirm) |
| Number of states | Fixed: two for the headline, three as a sensitivity; BIC reported for description | Choosing k by BIC per series or by corrected LR tests (Hansen 1992, Garcia 1998): a data-chosen choice the pre-registration would have to fix anyway |

## Consequences
- A test cuts the data after an origin and checks the real-time filtered and next-day
  probabilities do not change, for the filter alone and for the refit runner.
- The filter and smoother match statsmodels `MarkovRegression` to 1e-10 at given parameters.
- Changing any of these needs a new ADR.
