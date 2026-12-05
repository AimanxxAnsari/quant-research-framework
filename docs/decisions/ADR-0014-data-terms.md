# ADR-0014: follow each source's current terms (amends ADR-0002)

- **Date:** 2026-12-05
- **Status:** accepted; superseded by [ADR-0015](ADR-0015-public-data-only.md): Tiingo removed, not switched off; copyrighted FRED series removed

## Context
ADR-0002 committed no data but published derived results. An audit against current terms:

- Tiingo's Terms of Use (3 December 2026): on the free Starter plan, no persistent storage of
  Tiingo data or anything derived from it; no published analysis except qualifying derived
  products; predictive models and backtests only on a paid plan, for internal use, and never
  shared with others without an enterprise licence.
- FRED: third-party series (CBOE's VIX, OVX, GVZ; ICE, ECB, OECD, Bank of England) need the
  owner's permission beyond personal use; apps must show the FRED notice.
- Treasury: public domain. Bank of England SONIA: Open Government Licence v3.0 with a set
  attribution. Kenneth French library: free for research.

## Options considered
| Option | For | Against |
|---|---|---|
| Switch Tiingo off, withdraw the Pillar 2 and Pillar 4 results, keep the code (chosen) | Complies with the free plan; the engines, toolkit and tests stay | The market-data results leave the README until a new source |
| Buy a Tiingo enterprise licence | Keeps the results | From $250 a month; not justified here |
| Keep publishing "aggregated statistics" | The terms list them as possible derived products | Not on the Starter plan, which allows no persistence at all |

## Decision
- `collectors/tiingo.py` is switched off (`ENABLED = False`; `fetch` raises `DataTermsError`)
  and left out of the default sources; quality checks expect no prices while it is off.
- `qrf study pillar2` and `pillar4` refuse while it is off; their committed reports, figures and
  README sections are removed, and docs no longer quote their results.
- FRED's third-party series are used locally only (the monitor), never in published results.
- README "Data sources and terms" section with the FRED notice and the OGL statement.
- Earlier versions remain in git history.

## Consequences
- The README publishes the Pillar 5 synthetic results and the methods.
- Pillar 2 and Pillar 4 return on a source whose terms allow publication; for Pillar 4 that is
  a recorded deviation from the pre-registration, and the opened holdout is no longer unseen.
