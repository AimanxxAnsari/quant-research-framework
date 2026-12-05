# ADR-0015: public data only (supersedes ADR-0014)

- **Date:** 2026-12-05
- **Status:** accepted; amended by [ADR-0016](ADR-0016-attribution-and-eur-rate.md): the French collector, EONIA and SOFR were also removed

## Context
ADR-0014 switched Tiingo off but kept its collector. The decision since: steer clear of any
source whose terms restrict use, and work only with public data.

A check of every configured FRED series (FRED API, series notes, 2026-12-05) found a
third-party copyright notice on four: CBOE's VIXCLS, OVXCLS and GVZCLS, and the ECB's ECBDFR.
The other 33 carry none: Treasury and Federal Reserve series (yields, fed funds, H.10 FX),
SOFR, the euro short-term rate, SONIA, OECD short rates, EIA oil prices, BLS CPI and
unemployment.

## Options considered
| Option | For | Against |
|---|---|---|
| Remove the Tiingo collector and the four copyrighted series; price sources become a pluggable list, empty today (chosen) | Only public data; the backtester and its tests stay intact | No daily prices until a public source is built, so Pillar 2 and 4 cannot run |
| Keep Tiingo switched off (ADR-0014) | Easy to restore | Keeps restricted-source code in a public repo |

## Decision
- `collectors/tiingo.py`, its config and CLI options removed; `build.PRICE_SOURCES` is empty;
  quality checks expect no tickers while it is; `qrf study pillar2` and `pillar4` refuse with
  `DataNotFoundError`.
- VIXCLS, OVXCLS, GVZCLS and ECBDFR removed from `config/instruments.yaml`; the monitor shows
  WTI and Brent instead of volatility indices, and no ETFs.
- A test keeps those four series out of the config and the collectors public.
- The Kenneth French library blocks scripted downloads (HTTP 403 to non-browser clients); that
  is not worked around. If it is used, the file is downloaded by hand into `data/raw/`.

## Consequences
- Pillar 2 and Pillar 4 wait for a public price source (a separate decision).
- Earlier versions remain in git history.
