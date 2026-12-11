# Pillar 0: a reproducible, point-in-time data foundation

## Abstract
Every later result in this framework depends on data that is complete, correctly timestamped and
traceable. Pillar 0 builds a small but production-shaped data layer: collectors for FRED,
and the US Treasury (Tiingo and Kenneth French collectors were removed on 2026-12-05,
ADR-0015 and ADR-0016); an immutable, content-hashed raw archive;
deterministic clean tables in Parquet with a DuckDB warehouse; and data-quality checks that fail
loudly. The first build produced about 408,000 observations across 45 series (1947 to date),
with checks catching one real data event and one access failure. Since ADR-0017 the price table
holds only series built from public data: Treasury par-bond total-return indices (four until
2026-12-11, then seven with the 3, 7 and 20-year added for Pillar 6, ADR-0025).

## 1. Why this matters
Most backtest errors are data errors: look-ahead from using data before it was published,
survivorship, silent gaps, stale series, or a vendor revising history. Data engineering in
trading firms exists to prevent these. This pillar applies the same principles at personal scale.

## 2. Design principles
1. **Raw is immutable.** Downloads are stored as received, hashed, never edited (ADR-0003).
2. **Clean is derived.** Clean tables are a pure function of the raw layer, so rebuilding is
   deterministic.
3. **Lineage on every row.** `source_id`, `retrieved_at`, `raw_sha256`.
4. **Fail visibly.** Coverage, uniqueness, missing values, ranges, OHLC consistency, jumps and
   freshness are checked on every refresh (ADR-0004).
5. **Licensing respected.** No vendor data in the repository (ADR-0002).

## 3. Data
See the README table. FX series keep their native quote convention (USD per EUR vs JPY per USD),
recorded in the instrument master.

## 4. Results of the first build (2026-11-24)
| Table | Rows | Span |
|---|---|---|
| observations (FRED) | 280,490 | 1947-01 to 2026-11-23 (series-dependent) |
| observations (Treasury) | 127,883 | 1990-01-02 to 2026-11-23 |

**What the checks caught**
- **A volatility index failed its range check on 2020-04-20**, the day WTI futures settled
  negative. It was a real market event, not an error, so the bound was widened with a comment:
  bounds must flag impossible values, not unusual ones. (That series was later removed:
  ADR-0015.)
- **French library: HTTP 403.** The site blocks scripted downloads; the collector was later
  removed (ADR-0016), not worked around.

## 5. Limitations
- No ALFRED vintages yet (macro revisions); no release-time stamps.
- One price vendor; no cross-vendor reconciliation.
- Daily granularity only.

## 6. Next
Pillar 2 statistics toolkit on top of these tables.
