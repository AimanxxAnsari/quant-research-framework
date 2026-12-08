# ADR-0021: futures lab on a simulated market, with public positioning and inventories

- **Date:** 2026-12-08
- **Status:** accepted

## Context
The plan built Pillar 3 on EIA's NYMEX futures archive. That archive is CME settlement data, and
EIA's oil spot prices name a vendor as their source (ADR-0020). No public futures prices remain.

## Options considered
| Option | For | Against |
|---|---|---|
| Simulated Schwartz-Smith market with seasonality, plus CFTC positioning and EIA inventories (chosen) | Every mechanic is tested against a known answer; real data where it is public | No real futures returns |
| One-factor simulated market | Quicker | No long-term factor to recover, no seasonality |
| Skip Pillar 3 | No work | Loses the futures mechanics the plan is built around |

## Decision
Contract calendars come from published contract rules (CL, NG). A two-factor Schwartz-Smith
market (crude-like and gas-like, the gas one seasonal) generates 12 monthly contracts with a
storage regime. Real data: CFTC disaggregated Commitments of Traders (public domain, credited)
and EIA weekly crude stocks and natural gas storage (EIA surveys, public domain, credited).

## Consequences
- The roll reconciliation, curve analytics and Kalman fit are judged against the simulation's
  true values.
- The real-data study asks whether speculative positioning follows inventory tightness; it says
  nothing about futures returns.
