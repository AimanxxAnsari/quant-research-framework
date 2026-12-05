# ADR-0017: daily price series built from public data

- **Date:** 2026-12-05
- **Status:** accepted

## Context
After ADR-0015 no vendor supplies prices. Pillar 2 and Pillar 4 need daily price series, and
the user chose FX, bonds and oil from the public series already collected.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Bonds | Par-bond total-return index from each constant-maturity yield, repriced exactly each day (chosen) | Public domain (H.15); exact at any yield move; carry when the yield is unchanged | Ignores roll-down and the gap between the constant-maturity yield and any real bond |
| Bonds | Duration-convexity approximation | Simple | Less accurate on big moves; the exact price is just as cheap |
| Oil | Brent spot, EIA (chosen) | Public domain, positive throughout | Spot is not investable (storage); daily moves up to -47.5% in April 2020 |
| Oil | WTI spot | Longer history | Settled below zero on 20 April 2020: not a price series |
| FX | H.10 fixings, as before | Public domain | None |
| Prices | One value per day as open and close, high and low missing (chosen) | Honest about the data; same as FX | Range-based volatility estimators cannot run on these series |

## Decision
`data/public_prices.py` (`par_price`, `par_bond_returns`, `start_after_gaps`,
`build_public_prices`); `public_prices` in `config/instruments.yaml` (UST2Y_TR, UST5Y_TR,
UST10Y_TR, UST30Y_TR, BRENT); `build` writes them to the price table with lineage from the
underlying observations; quality checks expect every configured ticker; `qrf study prices`
fills the README block with a data-through date.

## Consequences
- Known-answer tests: par at y = c for any maturity; the textbook 10-year 5% bond at 6%
  (92.5613); constant yield earns the carry; a 1 bp move matches the modified duration.
- Pillar 2 and Pillar 4 can be rebuilt on these series (next stages); Pillar 4's asset change
  is a recorded deviation from its pre-registration.
