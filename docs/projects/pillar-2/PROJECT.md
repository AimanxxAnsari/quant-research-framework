# Pillar 2: statistics toolkit and cross-asset results

## Abstract
The toolkit (return distributions, five volatility estimators, lead-lag correlation, variance
ratios, Hurst and Lo's modified R/S) runs on public data only: four Treasury par-bond
total-return indices and six H.10 exchange rates (ADR-0018; Brent removed, ADR-0020). Range-based
volatility estimators are compared on synthetic bars, because public data give one price a day.
The first results (2026-11-20) used vendor prices and were withdrawn on 2026-12-05.

## 1. Questions
1. How non-normal are daily returns across bonds and currencies?
2. How biased are the volatility estimators when part of the variance arrives overnight?
3. How much does sampling time (noon FX fixing vs a 3:30 pm Treasury close) distort correlation?
4. Do weekly returns deviate from a random walk once multiple testing is controlled?
5. Is there evidence of long memory once short-range dependence is accounted for?

## 2. Methods
See [design](../../design/stats-toolkit.md) and conventions
([ADR-0005](../../decisions/ADR-0005-statistics-conventions.md)). Every estimator was first
validated on simulated data with a known answer.

## 3. Results
Generated tables, figures and the current numbers: [README, Pillar 2
results](../../../README.md#pillar-2-results). At the rebuild (data through 2026-12-03):
- **Fat tails:** every series has 36 to 134 times the normal number of 4-sd days; AUD is the
  most extreme (excess kurtosis 72).
- **Volatility estimators:** with a quarter of the variance overnight, Parkinson, Garman-Klass
  and Rogers-Satchell read 20% to 22% low; Yang-Zhang is 7% low and has the smallest error.
- **Non-synchronous data:** the 10-year index has a significant next-day link with the EUR, JPY,
  CHF and CAD fixings; the lag correction moves daily correlation towards weekly for EUR, JPY
  and CAD. The 30-year control shows no lag.
- **Variance ratios:** 9 of 40 tests significant after Holm: JPY and the 2- and 5-year indices.
  The bond result is partly mechanical (carry follows a slowly moving yield).
- **Long memory:** Lo's test rejects only for the 10-year index, 1 of 5 tests: weak evidence.

## 4. Limitations
- One value a day; no bid-ask, no highs or lows.
- The bond indices ignore roll-down and are indices, not traded bonds.
- Samples differ by series (EUR from 1999, the 2-year from 1976, the 10-year from 1962).
- No sub-period robustness yet.

## 5. Next
Pillar 4 reruns on the same public universe as a recorded deviation, with a fresh holdout.
