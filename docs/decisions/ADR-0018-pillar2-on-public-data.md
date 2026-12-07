# ADR-0018: Pillar 2 rebuilt on public data

- **Date:** 2026-12-07
- **Status:** accepted

## Context
Pillar 2's first results used vendor ETF prices and were withdrawn (ADR-0014, ADR-0015).
ADR-0017 built public daily series: Treasury par-bond total-return indices and Brent spot.
The statistics code is unchanged; only the assets and two study designs change.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Volatility estimators | Synthetic bars with a known volatility and overnight share (chosen) | The true answer is known, so bias is measured, not guessed; reproduces exactly | Says nothing about a real market's microstructure |
| Volatility estimators | Drop the comparison | Simple | Loses the clearest lesson of the pillar |
| Non-synchronous data | 10-year bond index (about 3:30 pm) against noon FX fixings, 30-year index as the control (chosen) | All public; the control is read at the same time as the lead | Smaller timing gap than the old 4 pm equity close |
| Assets | Four bond indices, Brent, six H.10 currencies (chosen) | Every series public domain | No equities; bond index returns carry a slowly moving yield |

## Decision
`studies/pillar2.py` reads `_prices()` (bond indices, Brent, EUR, JPY, GBP, AUD, CAD, CHF as
USD per unit). Range-based estimators run on `synthetic_bars()` (seed 20261207, 20% vol, 25%
of variance overnight, 78 five-minute steps a day). Commentary is computed, including whether
the lag correction moves daily correlation towards weekly and a note when bond indices fail the
variance-ratio test (carry drift).

## Consequences
- Pillar 2 results are back in the README, with a data-through date.
- Tests check the synthetic bars hit their target volatility and overnight share.
