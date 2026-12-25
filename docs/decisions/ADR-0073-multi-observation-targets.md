# ADR-0073: Targets built from several observations, and their vintage rule

- **Date:** 2026-12-25
- **Status:** accepted; amends ADR-0071 before the first ledger entry

## Context
ADR-0071 settled a forecast on one raw value for one observation date. The first real targets
need more than that:
- Pillar 11 variance forecasts: the sum of squared daily log returns over the next h days
  (ADR-0061), which needs h + 1 prices.
- Year-on-year changes, such as US CPI inflation: two index values a year apart.

With several inputs, revised series raise a second question: which release of each input
counts?

## Options considered
**How to express the target**
| Option | For | Against |
|---|---|---|
| A list of observation dates plus one transform from a short whitelist: `level`, `difference`, `pct_change`, `sum_sq_log_returns` (chosen) | Code settles every target the same way; the ledger can recompute the outcome on every read | New targets need a new transform and an ADR |
| A free-form formula string | Flexible | Code would have to evaluate text from the ledger; hard to verify |
| Store only the outcome, computed by the logging command | Simplest record | Nobody can check how the outcome was built |

**Vintage rule for several inputs**
| Option | For | Against |
|---|---|---|
| Each input at its own first release, each with its own snapshot hash (chosen) | One rule for every number ("its first print"); each input is checkable on its own; a later revision of an old input can never move a score | A year-on-year change can differ from the headline change the agency published, which uses the current vintage of the base month |
| All inputs from the snapshot that first contains the last date (same vintage) | Matches the published headline change | The base month's value depends on when the last month came out; two forecasts sharing a base month could settle on different base values |

For unrevised series (Treasury yields, H.10 exchange rates, not seasonally adjusted CPI) the
two rules give the same answer.

## Decision
- `ResolutionRule` holds `observation_dates` (strictly increasing; one for `level`, two for
  `difference` and `pct_change`, two or more for `sum_sq_log_returns`) and a `transform`.
  `resolve_after` is on or after the last date.
- A `ResolutionRecord` holds `inputs`: for each date its value, `first_seen_at` and
  `snapshot_sha256`, all read at that input's own first release. Its `value` is the transform
  of the inputs. The ledger recomputes it on every read and refuses a record where they
  disagree (tolerance 1e-12, for last-digit differences in `log` between platforms).
- Look-ahead: the outcome is known once its last input is known, so a resolution is refused
  unless the latest `first_seen_at` is after the forecast's `created_at`. Earlier inputs, such
  as the origin price of a variance forecast, may well be known when the forecast is made.
- **`schema_version` stays 1.** Nothing has been logged to the public ledger yet, so there is
  no old entry to keep readable. The golden-hash test was re-pinned once for the new format;
  from the first logged entry on it must never change again.

## Consequences
- Pillar 11 variance forecasts and year-on-year macro calls can be logged and settled.
- Prices derived in the clean layer (for example the par-bond indices built from yields,
  ADR-0017) are not raw-store values. The coordinator's `SnapshotSource` adapter must either
  serve them from the snapshot they were built from, with that snapshot's hash, or the
  forecast must target the raw series. This is a decision for step 12.3.
- Adding a transform later is a new ADR, but no schema change, since the transform is named in
  the record.
