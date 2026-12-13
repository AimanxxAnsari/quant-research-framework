# ADR-0060: Pillar 11 scope on public data

- **Date:** 2026-12-12
- **Status:** accepted

## Context
The roadmap row for Pillar 11 lists volatility clustering, the GARCH family, HAR-RV and the
variance risk premium. Two of these assume data we do not have:
- The variance risk premium needs implied volatility (VIX, MOVE, OVX). These are copyrighted
  or vendor indices, which ADR-0015 rules out.
- HAR-RV (Corsi 2009) is built on realised variance from intraday returns. We only have
  daily closes: H.10 noon FX rates and par-bond indices built from constant-maturity yields
  (ADR-0017), with no highs and lows, so no range estimators either.

## Options considered
**Replacing the variance risk premium**
| Option | For | Against |
|---|---|---|
| Volatility targeting (chosen) | Public data only; measures the economic value of each forecast (Fleming, Kirby and Ostdiek 2001); a published benchmark built from the same FRED yields (Harvey et al. 2018); a direct use for Pillar 9 | Answers a different question from the VRP |
| Drop it | Smallest scope | No economic test of the forecasts |
| VRP on a simulated market | Shows the mechanics | No real-data result |

**HAR without intraday data**
| Option | For | Against |
|---|---|---|
| Direct multi-horizon HAR on squared daily returns, 1, 5 and 22 days (chosen) | Keeps daily forecasts for Pillar 9; the 22-day target sums 22 squared returns, so most of the noise averages out | The 1-day target stays noisy; HAR loses the intraday information that gives it its edge in the literature |
| Weekly HAR on non-overlapping weekly realised variance | Cleaner target | About a fifth of the observations; no daily forecasts |
| HAR on absolute or log-absolute returns | Robust to outliers | Needs a bias correction back to variance; log losses are not robust to a noisy proxy (Patton 2011) |

**Model set**
| Option | For | Against |
|---|---|---|
| Core nine: GARCH, GJR, EGARCH x normal/t, HAR, EWMA 0.94, 21-day rolling (chosen) | Covers asymmetry and fat tails; baselines every model must beat; few trials to correct for | No long-memory model |
| Add FIGARCH and component GARCH | Fit the slow decay of FX volatility | Harder to estimate, slower, more trials |
| Minimal four | Fastest | Loses the normal-versus-t comparison |

## Decision
Pillar 11 forecasts variance with the core nine models, evaluates the forecasts with losses
that are robust to a noisy proxy (step 11.2) and tests their economic value by volatility
targeting on FX and Treasury returns (step 11.4). There is no variance risk premium study.

## Consequences
- The prior from the literature is that nothing beats GARCH(1,1) on exchange rates (Hansen
  and Lunde 2005), and that volatility targeting changes Sharpe ratios little for bonds and
  currencies while cutting tail risk (Harvey et al. 2018). The study is set up to confirm or
  reject these, not to find a winner.
- Pillar 2 and Pillar 4 already used these series; the pre-registration (step 11.3) says so.
- If an implied-volatility index ever becomes available under acceptable terms, the VRP can
  be added in a new ADR.
