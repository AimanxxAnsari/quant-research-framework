# ADR-0024: CFTC positioning and EIA inventory collectors

- **Date:** 2026-12-08
- **Status:** accepted

## Context
Pillar 3's real-data study (ADR-0021) needs positioning and inventories. Both are US government
data: the CFTC's information is public domain with acknowledgement requested, and EIA's survey
data are public domain with "Source: U.S. Energy Information Administration".

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| CFTC access | Public reporting API, filtered by market code (chosen) | No key, JSON, only the rows needed | Field names have quirks (a double underscore) |
| CFTC access | Yearly zipped history files | Complete, simple | Large; every market in every file |
| EIA access | Keyless weekly spreadsheets per series (chosen) | No key, so no registration or email shared | Old .xls format needs a reader (calamine) |
| EIA access | EIA API v2 | Clean JSON | Needs a registered key |
| Timing | Publication date = as-of date + a fixed lag per source (chosen) | Simple, no look-ahead on the normal schedule | A holiday delay of a day is not modelled |

## Decision
`collectors/cftc.py` and `collectors/eia.py` follow the fetch/parse pattern; the build adds
them to the observations table; quality checks cover them, including the identity that each side
of every COT report sums to open interest; `access.released()` gives the publication-dated view.

## Consequences
- 1,069 weekly reports per market since 2006 pass the identity check.
- Studies must use `released()` (or a later date) when asking what was known on a day.
