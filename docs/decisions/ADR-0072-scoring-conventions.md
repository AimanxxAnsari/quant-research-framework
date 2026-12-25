# ADR-0072: Scoring and calibration conventions

- **Date:** 2026-12-25
- **Status:** accepted

## Context
ADR-0070 picks the scores (Brier with CORP, log score, PIT and Berkowitz, pinball, FZ0). Each
has small choices (orientation, sign conventions, how ties and float limits are handled) that
change the numbers, so they are fixed here before any real forecast is scored.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| Orientation | Every score is negatively oriented: lower is better | Mixed orientation (for example a positive log likelihood): easy to read a table the wrong way round |
| Per-forecast output | Score functions return one value per forecast; callers average | Returning only the mean: no room for weighting or paired tests later |
| Reliability diagram | CORP: isotonic regression (PAV) of outcomes on forecasts, tied forecasts pooled first | Fixed bins: the diagram changes with the bin choice and is unstable on small samples |
| PAV implementation | scipy's `isotonic_regression` (C), checked in tests against a plain Python PAV | Own Python PAV in the hot path: measured about 23 times slower (162 against 7 microseconds on 500 values), and the study's power table makes about a million PAV calls |
| Decomposition | MCB, DSC, UNC from the CORP recalibration, for Brier and log score; the identity holds exactly | Murphy's binned split: depends on bins and has a within-bin term |
| Calibration test | Resample outcomes from the forecasts (y* ~ Bernoulli(p)), p-value = share of resampled MCB at least the observed, counting the observed sample | Hosmer-Lemeshow: binned, and its chi-squared reference is poor on small samples |
| Log score at p = 0 or 1 | Raise if an outcome given probability 0 happens | Returning inf or clipping p: the mean hides which forecast caused it, or the score is quietly changed |
| PIT for normal and t forecasts | Normal scores z computed directly: (y - loc)/scale, or in log space for t | z = Phi^-1(F(y)): F saturates at exactly 1.0 past about 8 standard deviations, losing the tail |
| Berkowitz test | Gaussian AR(1) alternative, LR on three restrictions, likelihood conditional on the first value (OLS) | Exact likelihood: one extra term, a numerical optimiser, no real difference at our sample sizes |
| VaR and ES | Lower-tail return convention: ES <= VaR < 0, level alpha (for example 0.025); FZ0 loss of Patton, Ziegel and Chen (2019) | Loss-side positive numbers: would flip the FZ0 formula and invite sign mistakes |
| Library cross-check | Own code only; `scoringrules` as a test-only cross-check if the coordinator adds it | properscoring: last released 2015 |

## Consequences
- Scores from different forecasters can be differenced and tested row by row.
- The resampling test assumes outcomes are independent given the forecasts. Overlapping
  horizons (for example weekly calls on a monthly target) break that, and will need a block
  version before they are tested.
- The Berkowitz test has low power against a forecast that ignores volatility clustering
  (the simulation study measures it), so it is reported alongside the log score, never alone.
