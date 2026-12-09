# Pillar 3: futures lab

## Abstract
The mechanics of futures, built and tested against known answers on a simulated market (no
public futures prices exist on terms we can use, ADR-0020), plus one pre-registered study on
real public data. Contract calendars follow the published CL and NG rules; a Schwartz-Smith
market with seasonality and a storage link generates 12 monthly contracts; a roll engine
reconciles stitched series with contract P&L exactly; curve analytics recover convenience yield
and the storage link; a Kalman filter estimates the model back. The real-data study finds no
detectable effect of EIA inventory surprises on managed money's positions in the following weeks.

## 1. Questions
1. Do the expiry rules reproduce real last trading days?
2. Does a stitched continuous series reconcile with the P&L of the contracts actually held?
3. Can the curve recover the convenience yield and the inventory link that generated it?
4. Can maximum likelihood recover the model's parameters, and which ones stay imprecise?
5. Real data: does managed money cut its net position after a bearish inventory surprise?

## 2. Methods
[Design](../../design/futures-lab.md); ADR-0021 to ADR-0024;
[pre-registration](PREREGISTRATION.md) for question 5.

## 3. Results
Generated numbers: [README, Pillar 3](../../../README.md#pillar-3-futures-lab).
- **Calendar:** known expiries match, including May 2020 crude, a Christmas and a Good Friday
  case.
- **Rolls:** 180 monthly rolls over the simulated 2010 to 2024; the Panama series changes by the
  summed contract P&L exactly, the ratio series matches the return index to 3.7e-14.
- **Curves:** the short-term factor is recovered from one spread to 1.8e-14; the storage link
  comes back as -1.005 (standard error 0.006) against -1.0.
- **Kalman fit:** all eight parameters within two standard errors; the drift and the
  short-term risk premium are the least precise, as on real crude oil.
- **Positioning (real data, through 2026-12-01):** no test significant after Holm. One week
  after a one-standard-deviation surprise, crude net positioning moves -0.085 points of open
  interest (the expected sign, p = 0.053 before correction); gas +0.058.

## 4. Limitations
- No real futures prices: the mechanics are proven on simulation only.
- The gas-like parameters are illustrative, not estimated.
- The positioning study has no prices, so it cannot separate a response to inventories from a
  response to the price move they cause; positions are weekly snapshots.

## 5. What went wrong and how I found it
- A seasonal-norm bug paired ISO weeks with calendar years; the levels chart showed a jump at
  the start of 2016. Fixed to the ISO year as the plan says, recorded as a deviation with both
  runs; the conclusion did not change. The first test I wrote for it passed on the buggy code
  too; the final one gives each ISO year its own level, so any pooling across years fails it.
- A roll commentary called the roll gaps "money a holder never earns"; on this sample they were
  negative, so the sentence is now computed from the sign.
