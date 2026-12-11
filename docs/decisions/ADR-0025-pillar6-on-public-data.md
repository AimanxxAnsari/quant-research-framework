# ADR-0025: Pillar 6 (pairs and statistical arbitrage) on public data

- **Date:** 2026-12-11
- **Status:** accepted

## Context
Pillar 6 covers pairs trading, cointegration, hedge ratios and PCA statistical arbitrage. The
usual setting is stock pairs, but no public source offers daily stock prices on terms that allow
reuse (ADR-0015). What we have is public: Treasury par yields (nominal and real), H.15
constant-maturity yields and the par-bond indices built from them (ADR-0017), H.10 FX fixings,
short rates for carry (ADR-0008), and the Pillar 5 generators.

Prior work points to three risks. Avellaneda and Lee (2010) report a lower Sharpe for PCA
stat arb in the journal version (0.9) than in the 2008 draft (1.44), so results are fragile.
Studies of FX and ETF pairs find that cointegration breaks down over time, and short samples
make cointegration tests unreliable. Most public pairs code screens many pairs and never corrects
for that screening.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Universe | Treasury curve + FX + simulated stock panel (chosen) | Uses every public source; the simulation gives known answers for PCA stat arb | Three kinds of market to describe |
| Universe | Treasury curve only | Cleanest economics (butterflies) | No pairs in the usual sense |
| Universe | FX only | Simple | Known weak result, few assets |
| Universe | Real stock pairs | The textbook case | No reusable public prices |
| Study | Pre-registered, run once, sealed holdout (chosen) | Same standard as Pillars 3 and 4 | Slower |
| Study | Toolkit and exploration only | Fast | Weak evidence |
| Methods | Distance, Engle-Granger, Johansen, rolling OLS vs Kalman hedge, OU and s-score, PCA residuals, copulas (chosen) | Covers the four groups in Krauss (2017) | Copulas add trials; capped by fitting them only to pairs that pass the screen |
| Curve tenors | Add 3, 7 and 20-year indices (chosen) | Standard butterflies (2s5s10s, 5s7s10s, 10s20s30s) | 20-year has a gap |

## Decision
- Add DGS3, DGS7 and DGS20 (H.15, Federal Reserve; FRED notes carry no copyright or permission
  line, checked 2026-12-11) and the UST3Y_TR, UST7Y_TR and UST20Y_TR par-bond indices. The
  index list stays in maturity order; a test enforces it.
- The 20-year yield was not published from 1987 to September 1993. The builder's gap guard
  starts UST20Y_TR on 1993-10-01.
- The source register now lists every collector (CFTC and EIA were missing) and no longer
  mentions oil prices; a test checks every collector has an entry.
- The real-data study is pre-registered before any statistic and judged with the Pillar 4
  toolkit (DSR, SPA, walk-forward, sealed holdout).

## Consequences
- The prices study now compares maturities over the common window (since 1993) instead of
  each series' own start. On that window volatility rises with maturity but return does not
  rise at every step, and the README says so.
- Open question for the pre-registration: the 30-year constant-maturity yield has values from
  2002 to 2006, when no new 30-year bonds were issued. How H.15 filled that stretch must be
  checked before curve PCA uses it; the fallback is to start 30-year curve trades in 2006.
- Pillars 2 and 4 keep their fixed four-index lists, so their results are unchanged.
