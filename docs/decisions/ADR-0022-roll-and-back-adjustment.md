# ADR-0022: roll rule and back-adjustment conventions

- **Date:** 2026-12-08
- **Status:** accepted

## Context
A continuous futures series needs a rule for when to switch contracts and a way to join their
prices. Volume or open-interest rolls are not possible without exchange data (ADR-0020).

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Roll timing | Fixed N business days before the last trading day (chosen, N = 5 by default) | Uses only the contract calendar; never near delivery | Ignores where liquidity actually moves |
| Roll timing | Volume or open-interest crossover | What desks do | Needs exchange data |
| Join | Panama (additive) back-adjustment (chosen, with ratio and return index alongside) | Price changes equal P&L per contract exactly | Can go negative; percentage changes meaningless |
| Join | Ratio (multiplicative) back-adjustment | Returns exact, stays positive | Price differences no longer equal P&L |
| Join | Return index | Returns exact, starts at 1 | Not a price level |
| Anchor | Back-adjust to today's contract (chosen) | Latest values are real prices | History is rewritten at each roll |

## Decision
`futures/roll.py` builds the schedule and all four series (unadjusted, Panama, ratio, return
index) together, with `reconcile` checking Panama against summed contract P&L and the ratio
series against the return index.

## Consequences
- P&L questions use Panama; return questions use the ratio series or return index; the
  unadjusted series is for display only.
