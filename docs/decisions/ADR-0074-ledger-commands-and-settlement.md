# ADR-0074: Ledger commands, the h-day settlement rule and Treasury targets

- **Date:** 2026-12-25
- **Status:** accepted for step 12.3; the logged model, series and horizons are fixed by the
  Pillar 12 pre-registration (step 12.4)

## Context
Step 12.3 turns the ledger into a weekly routine: log machine forecasts, settle them from the
raw store, and check in CI that nobody rewrote the file. Three things were open:
1. An h-day return is settled on the next h days the series publishes, and those are not known
   when the forecast is made (holidays, unscheduled closures such as national days of mourning).
2. The Pillar 11 Treasury series are par-bond indices built in the clean layer from H.15 yields
   (ADR-0017). They are not raw-store values, so the snapshot hash rule of ADR-0070 cannot be
   applied to them directly.
3. Where the file lives, and when logging may write.

## Options considered
**Naming the input dates of an h-day target**
| Option | For | Against |
|---|---|---|
| Origin plus `next_count` = h: the origin and the next h dates the series publishes (chosen) | Matches the Pillar 11 horizon exactly (the next h returns in the series); no calendar to maintain | The dates are only known at resolution; the resolver takes them from the earliest snapshot that has h dates after the origin |
| Fixed dates from a business-day calendar | All dates in the record up front | An unscheduled closure makes the forecast unresolvable |

**Treasury targets**
| Option | For | Against |
|---|---|---|
| Settle from the raw yields with a par-bond transform, `par_bond_sum_log_returns:M` (chosen) | Each daily par-bond return depends only on two consecutive yields and their dates, so the h-day index return is recomputed exactly from raw, hash-checked yields; checked on the real raw store: matches the clean-layer index to 1.5e-15 | One more transform to maintain; it must use the same function as the index build (it does: `par_bond_returns`) |
| Serve the rebuilt index from the snapshot it was built from, with that hash | No new transform | The index level is a product over the whole history, so a correction to any earlier yield shifts every later level; taking inputs from different snapshots at their own first release could create a return that never happened |
| Forecast the yield change instead | Plain raw series | A different quantity from the Pillar 11 forecasts, so the ledger would not test them |

**Logging guards**
| Option | For | Against |
|---|---|---|
| Write only with a clean tree (so `source_commit` is the code that ran) and the `pillar12-preregistration` tag present; `--dry-run` without either (chosen) | The commit in every record is honest; no real forecast before the pre-registration | The coordinator must commit before the weekly run |
| Write any time | Simplest | Records could name a commit that is not the code that ran |

## Decision
- The ledger file is `ledger/forecasts.jsonl`, committed empty in step 12.3.
- `qrf ledger verify [--against REF]` replays the chain and the rules; with a ref it also checks
  that the file is the ref's file plus new entries. CI runs it against `main` on every push and
  pull request.
- `qrf ledger log` runs the registered forecasters (Pillar 11 for now) and appends new records.
  Each stream (model, target series, horizon) gets at most one forecast per ISO week, so a
  refresh between two runs in the same week cannot add a second origin. The run is refused,
  with nothing written, if the raw store already holds a date after a record's
  `data_through`: the clean layer would be behind, and the first target value already public.
- `qrf ledger resolve` settles every due, open forecast through `RawStoreSource` (every stored
  snapshot, parsed, with its own hash). Inputs not yet published leave a forecast pending;
  any other problem is reported as failed and the command exits 1, but the run continues.
- `ResolutionRule.next_count` = h with a single origin date settles on the origin and the next
  h published dates; the key is written only when set, so earlier record shapes are unchanged.
- Pillar 11 forecasts are logged for two models, GARCH(1,1)-N and the 21-day mean of squared
  returns (the baseline it must beat, logged at the same moment so the two can be compared), as
  N(0, V_h) for the h-day log return, V_h being the model's variance forecast. FX targets are the log change of the H.10 series as quoted; Treasury
  targets use the par-bond transform on the raw DGS yields.
- `schema_version` stays 1: nothing has been logged yet.

## Consequences
- An FX series quoted as foreign currency per dollar (for example DEXJPUS) has the opposite sign
  to the Pillar 11 return. For a zero-mean normal forecast the log score is unchanged and the
  PIT becomes 1 - u, which the uniformity tests treat the same way.
- If a series ever inserts a date between the origin and an already settled date in a later
  snapshot, the settled forecast keeps the dates first seen; the inputs and their hashes show
  exactly what was used.
- Adding a forecaster (Pillar 9 VaR and ES, the Pillar 13 regime probability) means a new
  `Forecaster` and an entry in the pre-registration, once that pillar's own registration is
  tagged.
