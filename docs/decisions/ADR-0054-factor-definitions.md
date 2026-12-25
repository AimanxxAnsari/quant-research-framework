# ADR-0054: Factor definitions (step 10.4)

- **Date:** 2026-12-25
- **Status:** accepted

## Context
ADR-0050 drops Fama-French (no licence) and builds factors from our own data: curve level,
slope and curvature, and the FX dollar and carry factors. The definitions are fixed here, on
simulated data, before any real-data exposure is computed.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| Curve factors, headline | Empirical Diebold and Li (2006) proxies from three tenors: level (3M + 2Y + 10Y) / 3, slope 10Y - 3M, curvature 2 x 2Y - 3M - 10Y | PCA scores as the headline: loadings change with the window, so the factor's meaning drifts |
| Curve factors, also built | Daily Nelson-Siegel betas at the Diebold-Li decay (tau 1.37 years); PCA scores on `pairs/pca.py` | Free-decay daily fits: the decay is weakly identified day by day |
| FX returns | Log excess return of holding the currency against USD, rx_{t+1} = dq_{t+1} - fp_t, with the Pillar 7 forward premium and OECD rates lagged a month | Spot returns: leave out the carry, the point of the factor |
| Dollar factor | Equal-weighted average rx of every currency with a signal (`trend.portfolios.equal_weights`) | GDP or trade weights: need data we do not have |
| Carry factor | Long the 3 highest and short the 3 lowest differentials when at least 6 currencies have one (`top_bottom_weights`, the Pillar 7 rule) | Terciles: only 2 per leg with 6 to 8 currencies; a second carry definition: an extra trial |
| Timing | Weights chosen at t earn the return over (t, t+1]; a currency is eligible at t if it has a known signal and a price at t; if a held currency then has no return, `MissingValuesError` is raised | Same-period weights: look-ahead. Eligibility from whether next period's return exists (a first draft did this): look-ahead where currencies drop out. Counting a missing return as zero: a quietly wrong number |
| Exposures | OLS with an intercept, Newey-West t-statistics with a stated lag count | Plain OLS errors: overlapping and autocorrelated returns |
| Factor covariance | B Sigma_f B' + diag(residual variances), PSD checked | Using it as a ninth allocation trial: not in the agreed method list |

## Consequences
- Real-data factor series and exposures of the Pillar 7 strategies wait for the
  pre-registration; they are descriptive and make no new trading claim.
- Tests on simulated carry markets pin the definitions: with no noise the factors equal the
  rate terms exactly; a pure dollar shock cancels in carry; a carry premium appears only when
  uncovered parity fails.
