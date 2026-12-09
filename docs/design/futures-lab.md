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
| `futures/simulate.py` | Schwartz-Smith two-factor market with seasonality and a storage link; 12 monthly contracts | Built (3.2) |
| `futures/roll.py` | Roll calendar (N days before expiry) and back-adjustment: Panama, ratio, return-based | Built (3.3) |
| `futures/curve.py` | Contango/backwardation, roll yield, implied convenience yield, factor inversion, storage regression | Built (3.4) |
| `futures/kalman.py` | Kalman filter and maximum likelihood for Schwartz-Smith | Built (3.5, ADR-0023) |
| collectors `cftc`, `eia` | Disaggregated positioning; weekly crude stocks and gas storage | Built (3.6, ADR-0024) |

## Conventions
- Time to expiry: calendar days to the last trading day / 365.
- A contract trades up to and including its last trading day; position 1 is the nearest
  contract still trading.
- Holidays: NYSE-style set with the one-off closures in `SPECIAL_CLOSURES`; rules, not data.

## Simulated market (3.2)
- ln S = chi + xi + s(t); futures in closed form, ln F = exp(-kappa tau) chi + xi + A(tau) + s(T).
- States simulated exactly each business day (calendar days / 365); seeded.
- Crude-like defaults: Schwartz and Smith (2000) crude oil estimates (kappa 1.49, sigma_chi
  0.286, sigma_xi 0.145, rho 0.3). Gas-like: illustrative (kappa 2.0, sigma_chi 0.6, a 12%
  winter seasonal amplitude peaking in January).
- Storage link: ln I = ln I_bar - beta chi + noise, so tight markets have low stocks.
- Tests: E*[S_T] equals F(0, T) by Monte Carlo; the AR(1) coefficient, variances and shock
  correlation match the exact transition; long-dated futures ignore chi; winter gas costs more.

## Rolling (3.3, ADR-0022)
- Hold the contract at a chosen curve position among those whose roll date (N business days
  before the last trading day) is still ahead; switch at that close.
- P&L of one contract held: the old contract's change on a roll day, the new one's after.
- Panama adds later roll gaps, ratio multiplies by later roll ratios; both are anchored to
  today's contract, so history changes as new rolls arrive.
- Checks: Panama change equals summed P&L (exactly on the simulated market); ratio series
  rebased equals the return index (3.7e-14).

## Curve analytics (3.4)
- Roll yield = -ln(F2 / F1) / (tau2 - tau1); convenience yield = r - ln(F2 / F1) / (tau2 - tau1),
  net of storage. The simulation uses a flat 3% rate (it has no rates of its own).
- Under Schwartz-Smith one spread inverts exactly for chi (seasonal markets subtract s(T2) - s(T1)).
- Storage test: OLS of log inventory on convenience yield (sign) and on the recovered chi
  (recovers the simulation's storage beta within standard errors).
- Results: chi recovered to 1.8e-14; storage beta -1.005 (se 0.006) vs -1.0; calendar month
  explains 54% of the gas-like roll yield's variance.

## Kalman fit (3.5, ADR-0023)
- Weekly observations (every 5th business day) of contracts 1, 3, 6, 9 and 12; exact transition
  over the actual calendar gap; iid measurement error on log prices.
- State starts from the first date's least-squares cross-section with a wide prior; that date
  only initialises the filter.
- L-BFGS-B on transformed parameters; standard errors from a central-difference Hessian in
  original units.
- Result on the simulated crude-like market: all eight parameters within two standard errors;
  mu_xi and lambda_chi the least precise.

## Positioning study (3.7)
- `futures/positioning.py`: net positioning, seasonal surprise and norm (ISO year and week),
  alignment to the report published after each COT date, lead-lag regressions with Newey-West
  errors, Holm. Plan: docs/projects/pillar-3/PREREGISTRATION.md.

## Invariants
- The stitched return series equals the sum of the held contracts' P&L (the Pillar 3 "done when").
- No real futures or spot prices are stored anywhere in the repository or `data/`.

## Test plan
Known last trading days (including Good Friday and Christmas cases), closed-form futures prices,
simulated moments against theory, the roll reconciliation, convenience-yield recovery, and
Kalman parameter recovery within standard errors.
