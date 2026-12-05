# Pillar 2: statistics toolkit and first cross-asset results

## Abstract
[Result withdrawn on 2026-12-05: it came from Tiingo prices and CBOE's VIX, whose terms do not allow publishing results from them. See the README, Data sources and terms.]

## 1. Questions
1. How non-normal are daily returns across asset classes?
2. Which volatility estimator best tracks next-month realised volatility on SPY?
3. How much does sampling time (noon FX fixing vs 4 pm close) distort measured correlation?
4. Do weekly returns deviate from a random walk once multiple testing is controlled?
5. Is there evidence of long memory once short-range dependence is accounted for?

## 2. Methods
See [design](../../design/stats-toolkit.md) and conventions
([ADR-0005](../../decisions/ADR-0005-statistics-conventions.md)). Every estimator was first
validated on simulated data with a known answer.

## 3. Results
Generated tables and figures: [README, Pillar 2 results](../../../README.md#pillar-2-results).

Key findings at first run (data to 2026-11-20):
- [Result withdrawn on 2026-12-05: it came from Tiingo prices and CBOE's VIX, whose terms do not allow publishing results from them. See the README, Data sources and terms.]
- **Volatility estimators:** session-only estimators read about 2.5 vol points lower than
  close-to-close (they miss overnight gaps) yet correlate better with next-month realised vol;
  Yang-Zhang has the smallest forecast error.
- **Non-synchronous data:** next-day spillover is significant for AUD and EUR, absent for JPY; the
  lagged-covariance correction matches weekly correlation almost exactly. EWJ shows partial
  next-day reversal (Japanese market closed during US hours).
- **Variance ratios:** 3 of 44 tests significant after Holm, all for USD/JPY at longer horizons;
  the rest are consistent with random walks.
- **Long memory:** Lo's test rejects only for USO, which with 5 tests is weak evidence.
- [Result withdrawn on 2026-12-05: it came from Tiingo prices and CBOE's VIX, whose terms do not allow publishing results from them. See the README, Data sources and terms.]

## 4. Limitations
- Daily data only; range estimators assume continuous trading.
- Variance-ratio and Hurst results depend on sample period; no sub-period robustness yet.
- ETF data begin in 2000 or later; FX and rates go back further, so samples differ by series.

## 5. Next
Pillar 4 (backtester with costs and overfitting controls) and Pillar 5 (synthetic known-answer
suite) build directly on these functions.
