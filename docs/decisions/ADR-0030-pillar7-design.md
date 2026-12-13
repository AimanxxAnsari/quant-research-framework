# ADR-0030: Pillar 7 (trend, carry, cross-sectional momentum) design

- **Date:** 2026-12-12
- **Status:** accepted

## Context
The roadmap row for Pillar 7 is trend, carry, cross-sectional momentum and the FX
forward-premium regression. On public data (ADR-0015) that means 9 currencies against USD
with their short rates (ADR-0008, ADR-0016), and the Treasury curve with its par-bond indices
(ADR-0017).

Pillar 4 already ran 546 single-asset timing rules on these series, including time-series
momentum. The result was null, and it opened every currency period through 2026 (ADR-0019).

The design was agreed with the owner on 2026-12-12, after research into:
Lustig, Roussanov and Verdelhan (2011); Menkhoff, Sarno, Schmeling and Schrimpf (2012);
Moskowitz, Ooi and Pedersen (2012); Koijen, Moskowitz, Pedersen and Vrugt (2018); Fama (1984);
and Du, Tepper and Verdelhan (2018).

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Studies | FX carry portfolios, bond carry and roll-down, the Fama regression, and momentum (cross-sectional currency momentum; a volatility-scaled trend portfolio across the 16 series) (chosen) | Portfolios across assets, which Pillar 4 did not test | Momentum overlaps most with Pillar 4 and is likely weak on 9 majors |
| Timing | Monthly at month ends; monthly OECD rates lagged one month, daily rates same day (chosen) | Matches the papers; no look-ahead from publication delays | The engine re-trades to the target daily, so monthly targets also make small drift trades (1 bp a side) |
| Timing | Daily rebalancing | Faster reaction | The monthly rates do not change daily; more costs |
| Portfolios | Terciles as the headline, rank weights as robustness (chosen) | Comparable with the carry papers; uses all 9 as a check | Two constructions, both fixed in advance |
| Evaluation | One pre-registered specification per study from the papers, full history with Pillar 4's use disclosed, a frozen forward holdout from 2027-01-01 (chosen) | Nothing tuned, so nothing to overfit; a clean forward test | The full-history result has been seen in part by Pillar 4 |
| Evaluation | Development and holdout split | Usual | No past period is unseen for the currencies |
| Forward rates | Interest differentials under covered interest parity (chosen) | The only public option | CIP has failed since 2008 (Du, Tepper and Verdelhan 2018); every result says so |

## Decision
- Package `trend`:
  - `calendar` (month-end decisions);
  - `carry` (rates as known at a decision, date by date, so the EUR splice is handled);
  - `portfolios`;
  - `momentum`;
  - `bonds` (curve interpolation, par duration, bond price, carry and roll-down);
  - `fama` (statsmodels Newey-West);
  - `simulate`.
- The definitions are in `docs/design/trend-carry.md`.
- Step 1 adds no data source: the constant-maturity yields from 3 months to 30 years are already
  collected.

## Consequences
- Known-answer tests:
  - the Fama slope (-1, 0 and 1) is recovered;
  - the tercile carry premium equals its known value;
  - momentum finds trends only when they exist;
  - volatility scaling hits 40%;
  - carry and roll-down is exact for zero-coupon bonds on a static curve, and within 2% of the
    month's return for par bonds (first order).
- Next is the pre-registration. No real-data statistic is computed before it is merged and
  tagged.
