# Design: data foundation (Pillar 0)

**Status:** accepted · 2026-11-24 · Package: `quant_research.data`

## Purpose
One reproducible, point-in-time-aware data layer that every later pillar reads from.

## Components
| Module | Responsibility |
|---|---|
| `settings` | repo root, data paths (`QRF_DATA_DIR`), config loading, secrets from `.env` |
| `http` | GET with timeout, retries + exponential backoff on 429/5xx/network errors, no retry on other 4xx, URL redaction |
| `raw_store` | immutable snapshots + manifest (ADR-0003) |
| `collectors/*` | `fetch()` (network -> raw store) and `parse()` (bytes -> tidy frame, pure) per source |
| `build` | latest snapshots -> clean Parquet tables + DuckDB views, atomic writes |
| `quality` | checks -> PASS/WARN/FAIL table and `health.md` (ADR-0004) |
| `cli` | `qrf fetch / build / check / refresh` |

## Tables
**observations** (long): `series_id, date, value, source_id, retrieved_at, raw_sha256`.
One table for all scalar time series keeps joins and checks uniform.

**prices**: `ticker, date, open, high, low, close, volume, adj_open, adj_high, adj_low,
adj_close, adj_volume, div_cash, split_factor` + lineage. Raw prices for anything tied to traded
levels; adjusted prices for returns.

**series**: catalogue with name, asset class, unit, frequency (from `config/instruments.yaml`).

## Source specifics
| Source | Unit of download | Notes |
|---|---|---|
| FRED | one JSON per series, full history | "." means missing (holidays) and is dropped; FX quote conventions differ by series (USD per EUR vs JPY per USD) and are recorded in the instrument master |
| Treasury | one CSV per curve per year | tenor headers vary ("1 Mo", "1.5 Month"); normalised to `UST_PAR_1M`, `UST_PAR_1.5M`... |

## Short rates per currency (added 2026-11-26, ADR-0008)
`quant_research.data.rates` turns the FRED short-rate series into one calendar-day rate per
currency (percent per annum), for FX carry and cash in the backtester.

- **Config:** `short_rates` in `config/instruments.yaml` lists each currency's day count (360 or
  365) and its segments in order; each segment is a FRED series used up to an `until` date, and
  only the last is open-ended. `parse_specs` validates this and raises `ConfigError`.
- **Splice:** `splice(spec, observations, end)` is a pure function. Daily series are carried
  over closed days for at most 7 days; monthly OECD averages cover their month and at most one
  unpublished month after it. Any longer gap raises `MissingValuesError`.
- **Access:** `short_rates(settings, currencies, end)` reads the warehouse and returns one
  column per currency; `day_count(settings, currency)` returns its basis.
- **Health:** `qrf check` runs the splice for every currency and reports PASS / FAIL.
- **Use:** accrual uses the rate in force over each day. Signals built from rates must lag them
  (monthly averages are published weeks later).

## Public price series (added 2026-12-05, ADR-0017)
- Built in `build` from observations, not collected: `public_prices.build_public_prices`.
- `par_bond`: index starting at 100; daily return $c\,\Delta t + P(y_t; c, M - \Delta t) - 1$ with
  $c = y_{t-1}$, semi-annual coupons, $\Delta t$ = calendar days / 365, exact repricing.
- `spot`: a published price; refuses a zero or negative price. None configured: EIA's oil spot
  prices are vendor data (ADR-0020).
- Each series starts after its last gap longer than 15 calendar days; open = close; high and
  low missing; lineage `source_id` = `public:<source>` with the underlying snapshot's hash.

## CFTC and EIA (added 2026-12-08, ADR-0024)
- `cftc`: the CFTC public reporting API (no key), one payload per market (CL 067651, NG 023651);
  series `COT_<root>_<field>`. Quality: each side of every report sums to open interest.
- `eia`: EIA's keyless weekly spreadsheets for survey data only (WCESTUS1, gas storage
  NW2_EPG0_SWO_R48_BCF); never EIA prices (ADR-0020).
- `access.released()` dates each value by its publication: CFTC +3 days (Friday), EIA crude +5
  (Wednesday), gas +6 (Thursday). Holiday delays of a day are not modelled.

## Invariants
- Clean tables are a pure function of the raw layer (idempotent build, tested).
- Every clean row carries lineage to its raw snapshot.
- No secrets in code, manifests, logs or the repository.
- Failed sources are reported per source; other sources still refresh.
- Every configured currency has a gap-free short rate from its first observation onwards.

## Known gaps / next steps
- French library download returns HTTP 403 to this client (see devlog 2026-11-24).
- Point-in-time macro (ALFRED vintages) and release calendars: Pillar 8 territory.
- Exchange calendars per instrument; CFTC / EIA collectors when pillars need them.
- Daily overnight rates for JPY, CHF, AUD, CAD, NOK, NZD and SEK (not on FRED; monthly OECD
  averages are used instead).

## Test plan
Offline tests with synthetic payloads in each source's format: parsers; raw store (read-only,
dedup, new snapshot on change, tamper detection, URL redaction); build idempotency and lineage;
planted errors (99% yield -> range FAIL; low > close -> OHLC FAIL; +150% day -> jump WARN;
missing ticker -> coverage FAIL; stale data -> freshness WARN). Short rates: segment switch on
the exact `until` date, weekend carry, gap beyond the fill limit -> `MissingValuesError`, monthly
carry boundary, config validation, health-check FAIL on a planted gap.
