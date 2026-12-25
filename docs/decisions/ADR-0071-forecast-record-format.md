# ADR-0071: Forecast record format and ledger conventions

- **Date:** 2026-12-25
- **Status:** accepted; resolution rule and resolution fields amended by
  [ADR-0073](ADR-0073-multi-observation-targets.md) before the first entry

## Context
ADR-0070 makes the forecast ledger a public, append-only, hash-chained file. Once real
forecasts are in it, the format can never change without breaking verification of the old
entries, so it is fixed here before the first entry.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| File | One JSONL file, one entry per line, UTF-8, every line ending in a newline | One file per forecast: easy to delete one without a trace. A database: not reviewable in a diff |
| Line form | Canonical JSON: sorted keys, no spaces, non-ASCII kept, NaN and infinity refused; the line must equal its canonical text byte for byte | Free-form JSON: two texts for one record, so a cosmetic edit could not be told from a real one |
| Entry | `seq` (0, 1, 2, ...), `prev_hash`, `kind` (`forecast` or `resolution`), `body`, `schema_version` (1), `hash` | Hashing the body alone: entries could be reordered without changing any hash |
| Hash | SHA-256 of the canonical entry without `hash`; the first `prev_hash` is 64 zeros | Merkle tree: proves single entries cheaply but adds code we do not need at this size |
| Resolution | A separate `resolution` entry naming the forecast id; the forecast line is never touched | Writing the outcome into the forecast line: an edit, which the chain would reject |
| Times | Timezone-aware UTC, ISO 8601 with microseconds; times never go backwards from one entry to the next | Local time: ambiguous across clock changes |
| Dates | `YYYY-MM-DD` for `data_through`, `observation_date`, `resolve_after`, `opens_on` | Timestamps for calendar dates: false precision |
| Forecast id | Chosen by the caller and unique in the file (the logging command will build it from model, target, horizon and date) | Random UUIDs: not reproducible, harder to read |
| Forecast fields | `forecast_id`, `created_at`, `data_through`, `source_model`, `source_commit` (7 to 40 hex), `target` (series id, definition, units), `horizon` (length and unit), `resolution` (rule), `payload`, `opens_on` | A free-text description: cannot be resolved by code |
| Payloads | `probability` (operator, threshold, probability in [0, 1]); `quantiles` (levels strictly inside (0, 1) and increasing, values not decreasing); `distribution` (normal: loc, scale; Student-t: loc, scale, df > 2) | Arbitrary scipy distributions: too much freedom to make a record that cannot be scored the same way later |
| Resolution rule | `first_published`: the value for `observation_date` in the earliest raw snapshot of `source`/`dataset` that contains it, no earlier than `resolve_after` | Resolving on a fixed calendar date regardless of data: may read a value not yet published |
| Resolution fields | `forecast_id`, `resolved_at`, `observation_date`, `value`, `source`, `dataset`, `first_seen_at` (snapshot retrieval time), `snapshot_sha256` | Value only: nobody could check where it came from |
| Look-ahead | A resolution is refused if its value was first seen at or before the forecast's `created_at` | Trusting the logger: a late "forecast" of a known number would score perfectly |
| Sealed entries | `opens_on` set: logged at once, never resolved or scored before that date (ADR-0070) | A separate sealed file: two chains to keep in step |
| Verification | Every read replays the whole chain and the rules (unique ids, one resolution each, sealed dates, resolution rules, time order); writes verify first and append with fsync; a check that one file is another plus new entries, for CI | Trusting the writer: hand edits and a rebuilt chain would pass |
| Tail cuts | Caught only against a head hash recorded elsewhere (`expected_head`): the pushed commit or the monthly tag | Claiming the chain alone proves completeness: it does not |

## Consequences
- A record that breaks any rule cannot be built, so the ledger never holds one.
- Changing the format means `schema_version` 2, read side by side with version 1. Old entries
  are never rewritten.
- The golden-hash test pins the hashing: if it changes, every published entry would stop
  verifying, so the test must never be updated to match new code.
