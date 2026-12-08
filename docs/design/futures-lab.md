# Futures lab (Pillar 3)

## Purpose
Learn and test the mechanics of futures: contract calendars, rolling, back-adjustment, carry and
roll yield, curve shape, convenience yield and a two-factor price model. There are no public
futures prices (ADR-0020), so the price side runs on a simulated market with known answers, and
the real-data side uses public positioning (CFTC) and inventories (EIA surveys).

## Components
| Module | Role | Status |
|---|---|---|
| `futures/calendar.py` | Exchange business days; CL and NG last trading days; contract list by curve position | Built (3.1) |
| `futures/simulate.py` | Schwartz-Smith two-factor market with seasonality and a storage regime; 12 monthly contracts | Next (3.2) |
| `futures/roll.py` | Roll calendar (N days before expiry) and back-adjustment: Panama, ratio, return-based | 3.3 |
| `futures/curve.py` | Contango/backwardation, roll yield, implied convenience yield | 3.4 |
| `futures/kalman.py` | Kalman filter and maximum likelihood for Schwartz-Smith | 3.5 |
| collectors `cftc`, `eia` | Disaggregated positioning; weekly crude stocks and gas storage | 3.6 |

## Conventions
- Time to expiry: calendar days to the last trading day / 365.
- A contract trades up to and including its last trading day; position 1 is the nearest
  contract still trading.
- Holidays: NYSE-style set with the one-off closures in `SPECIAL_CLOSURES`; rules, not data.

## Invariants
- The stitched return series equals the sum of the held contracts' P&L (the Pillar 3 "done when").
- No real futures or spot prices are stored anywhere in the repository or `data/`.

## Test plan
Known last trading days (including Good Friday and Christmas cases), closed-form futures prices,
simulated moments against theory, the roll reconciliation, convenience-yield recovery, and
Kalman parameter recovery within standard errors.
