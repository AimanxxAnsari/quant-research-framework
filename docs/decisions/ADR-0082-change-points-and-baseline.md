# ADR-0082: Change-point and baseline conventions

- **Date:** 2026-12-25
- **Status:** accepted

## Context
ADR-0080 adds PELT for offline dating, Bayesian online change points (BOCPD) for real time,
and a volatility-threshold regime as the simple baseline. Each has settings that change what
it finds, so they are fixed here before any real data is used.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| PELT cost | Gaussian change in mean and variance, $C = n \ln \hat\sigma^2$ with the variance floored at 0.1% of the sample's | Mean-only cost: regimes in these series are mostly in volatility (Ang and Timmermann 2012) |
| PELT penalty | $3 \ln T$ (BIC, three parameters per change) | Hand-tuned or cross-validated penalties: a data-chosen setting. MBIC: tried later as a sensitivity if needed |
| PELT minimum segment | 10 days | Two days: allows single-outlier segments with a near-zero variance |
| PELT check | Must equal the unpruned $O(T^2)$ optimal partitioning exactly; `ruptures` (`model="normal"`) as a test-only cross-check when installed | Trusting pruning without a reference |
| BOCPD prior | Normal-Gamma: $\mu_0 = 0$, $\kappa_0 = 1$, $\alpha_0 = 1$, $\beta_0 = \alpha_0 v_0$ with $v_0$ the variance of a training window known at the time (the first 250 days in tests) | A prior from the whole sample: leaks the future |
| BOCPD hazard | Constant, one change per 250 days expected | A data-fitted hazard: another tuned setting |
| BOCPD run lengths | Capped at 1,000, the oldest merged into the top cell | No cap: cost grows with the sample. Tested: a cap of 400 gives the same alarms |
| BOCPD alarm | The most probable run length falls by 10 or more days, and the implied start of the new segment is at least 21 days from the last alarm's implied start | $P(r_t = 0)$: with a constant hazard it stays near the hazard rate and carries no signal. A bare drop: flickers several times after a weak change |
| Scoring | A true change is detected by the first unused alarm within 63 days after it (offline: 30 days either side); delay = alarm day minus change day; other alarms are false, reported per 1,000 days | Matching any alarm near a change: counts flicker as detections |
| Volatility-threshold baseline | Turbulent when the Pillar 11 EWMA forecast (lambda 0.94) is above its expanding median, from 252 days of EWMA history | A full-sample median: look-ahead. A rolling 21-day volatility: noisier and a second baseline to justify |

## Consequences
- Change points stay descriptive (ADR-0080): their dates are compared with known events.
- The baseline is causal and reuses the Pillar 11 EWMA, so any regime model has to beat a rule
  built from the same forecast family as Pillar 11's simplest model.
