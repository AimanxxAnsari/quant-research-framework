# ADR-0019: Pillar 4 rerun on public data, with two holdouts

- **Date:** 2026-12-07
- **Status:** accepted

## Context
The pre-registered study's ETF trials used vendor prices and were withdrawn (ADR-0015). Its
original holdout (from 2021-12-01) had already been opened, including walk-forward selections
on every currency, so no part of 2021 to 2026 is unseen for the currencies.

## Options considered
| Option | For | Against |
|---|---|---|
| Holdout A from 2023-12-01, verdict on the new assets only, plus a frozen forward holdout B (chosen) | A result now on assets no rule has touched; a fully clean test later for every asset | Two holdouts to explain; holdout B waits a year |
| Forward holdout only | Clean for every asset | No out-of-sample answer for a year |
| Drop the currencies | Every result unseen | Loses the registered currency trials |

## Decision
Recorded as the 2026-12-07 deviation in the pre-registration, tagged
`pillar4-deviation-public-data` before any rule ran on the new assets. Bonds and Brent are
long/flat against buy-and-hold at 2 bp, close-only rules (546 trials). Each asset runs to the
last date with both its price and its short rates. Holdout A was opened once (tag
`pillar4-holdout-a-opened`); the selections for holdout B are frozen in
`forward_frozen.json`, and `run_forward` refuses to open it before 2027-12-01 or twice.

## Consequences
- With no development survivors, the registered forwarding rule picked ten currency trials, so
  holdout A's unseen evidence is the walk-forward picks on the five bond and oil series. This
  was not changed after the results were seen.
- Holdout B starts for each asset the day after its own holdout A ended.
