# ADR-0020: no EIA oil prices (spot or futures)

- **Date:** 2026-12-07
- **Status:** accepted; amends ADR-0017, ADR-0018 and ADR-0019

## Context
WTI and Brent spot (FRED's DCOILWTICO and DCOILBRENTEU) carry no copyright note on FRED and are
credited to the U.S. Energy Information Administration. EIA's own daily spot price table says
"Source: Refinitiv": they are vendor data that EIA republishes. EIA's reuse policy says material
licensed from private companies may be protected. While planning Pillar 3 the same check showed
EIA's NYMEX futures archive is exchange settlement data, which CME licenses.

## Options considered
| Option | For | Against |
|---|---|---|
| Remove both oil series and the futures archive (chosen) | Same rule as every other source: steer clear of restricted data | Loses the only commodity in Pillars 2 and 4 |
| Keep them, credited to EIA | Facts republished by a US agency | The original source is a vendor; exposure remains |
| A government survey oil price (monthly acquisition cost) | EIA's own survey | Monthly; a different object; more checks needed |

## Decision
DCOILWTICO and DCOILBRENTEU are removed from the configuration (a test refuses them), BRENT from
the public price series, Pillar 2 and Pillar 4 (pre-registration deviation 2026-12-07 b), the
monitor shows no oil, and local copies were deleted. The check for every source now reads the
original publisher's source line, not only FRED's notes.

## Consequences
- Pillar 2 and Pillar 4 run on four Treasury indices and the currencies only.
- Pillar 4's development tests were re-run on 507 trials; holdout A was rebuilt from saved
  returns (`rebuild_holdout`), refusing any change to a frozen selection.
- Pillar 3 (futures) is built on a simulated market, with public positioning and inventory data.
