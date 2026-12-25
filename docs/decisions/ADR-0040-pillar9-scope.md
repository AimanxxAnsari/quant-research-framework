# ADR-0040: Pillar 9 scope on public data

- **Date:** 2026-12-25
- **Status:** accepted

## Context
The original plan asked for VaR and ES on a personal ETF portfolio, an oil supply shock and
equity stress tests. ADR-0015 (public data only) and ADR-0020 (no public oil prices) rule
these out. What we do have: seven Treasury total-return indices and nine currencies (ADR-0017),
the Pillar 7 trend strategy built on them, and the GARCH family from Pillar 11. The owner
agreed the choices below on 2026-12-25 (brainstorm questions 1 to 6, all option A).

## Options considered
| Question | Chosen | Rejected and why |
|---|---|---|
| Books | Equal-risk Treasury and FX book, the Pillar 7 volatility-scaled trend book, and each single series | Single series only: no aggregation, copula or stress story. Waiting for Pillar 10: blocks this pillar on another |
| Methods | Historical simulation, EWMA normal, GARCH-t, filtered historical simulation (FHS), GARCH-EVT; Monte Carlo for books and as a check | CAViaR: a non-smooth quantile regression to maintain for one more trial. Only historical, normal and MC: misses the methods that usually pass |
| Levels | 99% VaR (backtesting, Basel traffic light) and 97.5% ES (FRTB), with VaR at 97.5% as well | One level only: ES backtests (Acerbi-Szekely Z2, FZ0) need VaR at the ES level |
| Backtests | Kupiec, Christoffersen independence and conditional coverage, Basel traffic light, dynamic quantile (DQ), Acerbi-Szekely Z2, FZ0 comparative with a Diebold-Mariano style test; sizes measured by simulation first | Kupiec, Christoffersen and traffic light only: leaves ES untested and clustering partly hidden |
| Copulas | Own d-dimensional Gaussian and t copulas in `risk/copula.py`, building on `pairs/copula.py`; the `copulae` library only as a test cross-check if added | `copulae` at run time: last release February 2025, a dependency for a few dozen lines |
| Stress | Historical windows (1994 bonds, 2008, March 2020, 2022), level, slope and curvature shocks from curve PCA, reverse stress search inside a Mahalanobis plausibility region (Breuer et al. 2009). No oil | Historical windows only: no hypothetical or reverse stress |
| Horizon | 1 day headline; 10 days as a sensitivity showing where square-root-of-time fails, overlap flagged | 10-day headline: very few independent observations |

## Decision
Pillar 9 measures one-day risk with the five methods above on single series and two books,
backtests them with the full set of tests, and adds copula, stress and reverse-stress tools.
Steps: 9.1 measures, 9.2 backtests with simulated size and power, 9.3 books, copulas and
stress, 9.4 pre-registration (needs the owner's approval), 9.5 real-data study.

## Consequences
- `risk/var.py` (Pillar 5) stays unchanged; a golden-hash test guards it.
- Every real-data number waits for the merged and tagged pre-registration.
- These series were already used by Pillars 2, 4, 6, 7 and 11; the pre-registration says so.
