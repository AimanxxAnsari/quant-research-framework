# Forecast ledger and calibration (Pillar 12)

Package: `src/quant_research/forecast/`. Decisions: [ADR-0070](../decisions/ADR-0070-pillar12-forecast-ledger-scope.md)
(scope), [ADR-0071](../decisions/ADR-0071-forecast-record-format.md) (record format),
[ADR-0072](../decisions/ADR-0072-scoring-conventions.md) (scoring conventions),
[ADR-0073](../decisions/ADR-0073-multi-observation-targets.md) (targets built from several observations).

## Purpose
Keep an honest public track record of forecasts. Each forecast is logged when it is made,
with the code commit and the data it used, and is never edited. When the outcome is known it
is settled on the value first published and scored with proper scoring rules. Calibration
charts and scores then come from the ledger alone.

## Steps
| Step | Content | Status |
|---|---|---|
| 12.1 | Record format, hash chain, append-only ledger with sealed entries, first-published resolution; ADR-0070, ADR-0071 | PR #42 |
| 12.2 | Proper scores and calibration: Brier with CORP reliability and MCB/DSC/UNC, log score, PIT and Berkowitz, pinball, FZ0; seeded simulation study; ADR-0072 | this PR |
| 12.3 | Coordinator's weekly logging command (below); Pillar 11 forecasts first | coordinator |
| 12.4 | Pre-registration of what is scored and when (or ADR-0070 serves; owner to decide) | owner |
| 12.5 | First calibration write-up, generated from the ledger, after 3 to 6 months of resolved forecasts | later |

## Modules
| Module | Contents |
|---|---|
| `errors.py` | `LedgerError` family: `LedgerIntegrityError`, `SealedForecastError`, `DuplicateForecastError`, `ResolutionError`; `InvalidForecastError` |
| `records.py` | `Target`, `Horizon`, `ResolutionRule`, payloads (`ProbabilityForecast`, `QuantileForecast`, `DistributionForecast`), `ForecastRecord`, `ResolutionRecord`; all frozen and validated on construction |
| `chain.py` | `canonical`, `entry_hash`, `Entry`, `verify_lines(lines, expected_head)`, `assert_append_only(old, new)` |
| `ledger.py` | `Ledger(path)`: `state`, `append_forecast`, `append_resolution`, `resolved_pairs(today)`; `ensure_open`, the one sealed-date guard |
| `transforms.py` | `apply_transform`: `level`, `difference`, `pct_change`, `sum_sq_log_returns` (ADR-0073) |
| `resolve.py` | `VintageSnapshot`, `SnapshotSource` protocol, `first_published`, `resolve` (every input at its own first release) |
| `scores.py` | `brier`, `log_score_binary`, `log_score_normal`, `log_score_t`, `pinball`, `fz0`, `normal_var_es` (known answer) |
| `calibration.py` | `reliability` (CORP curve), `decompose` (MCB, DSC, UNC for Brier or log score), `mcb_test` (resampling p-value) |
| `pit.py` | `pit_normal`, `pit_t`, `z_normal`, `z_t` (normal scores without float saturation), `berkowitz`, `berkowitz_z` |
| `evaluate.py` | `score_ledger(ledger, today)`: one scored row per resolved, open forecast; the only path from ledger to scores |

## The chain
Entry $n$ stores the hash of entry $n-1$ and its own hash

$$h_n = \mathrm{SHA256}\big(\mathrm{canonical}(\text{seq}_n, h_{n-1}, \text{kind}_n, \text{body}_n, \text{schema})\big), \qquad h_{-1} = 0^{64}.$$

Changing any byte of entry $k$ changes $h_k$, so either line $k$ fails its own check or, if
someone recomputes $h_k$, line $k+1$'s `prev_hash` no longer matches. Deleting, inserting or
swapping lines also breaks `seq` and `prev_hash`. Cutting lines off the end leaves a shorter
valid chain, so completeness is checked against a head hash kept elsewhere: the pushed commit
on GitHub, or the coordinator's monthly tag.

## Rules checked on every read and write
| Rule | Error |
|---|---|
| Chain, canonical form, `seq` order | `LedgerIntegrityError` |
| Forecast ids are unique | `DuplicateForecastError` (on append) |
| Entry times never go backwards | `LedgerIntegrityError` |
| A resolution names a logged, unresolved forecast and matches its rule (source, dataset, observation dates) | `ResolutionError` |
| The outcome equals the rule's transform of the recorded inputs | `ResolutionError` |
| No resolution before `resolve_after` | `ResolutionError` |
| No resolution of a sealed forecast before `opens_on`; scoring skips it too | `SealedForecastError` |
| The last input was first seen after the forecast was made | `ResolutionError` |

When the file is replayed, the same resolution rules run again, so a chain someone rebuilt by
hand (with fresh hashes) that settles a sealed forecast early still fails.

## Resolution
`first_published(snapshots, date)` takes the earliest raw snapshot, by retrieval time, that
contains the observation date, and returns its value, retrieval time and SHA-256. Later
revisions are ignored. The raw store keeps every download (ADR-0003), so this works for
revised series such as CPI without a new data source. It is the first value our downloads
saw, so the retrieval time is an upper bound on the release time (ADR-0070).

Targets built from several observations (ADR-0073) name their dates and a transform. Each
input is read at its own first release and stored with its own snapshot hash, and the outcome
is the transform of the inputs:

| Target | Dates | Transform |
|---|---|---|
| A level, such as the unemployment rate | 1 | `level` |
| A change, such as a yield move over a month | 2 | `difference` |
| Year-on-year CPI inflation, percent | 2, a year apart | `pct_change` |
| Variance over $h$ days (Pillar 11) | $h + 1$ prices | `sum_sq_log_returns`: $\sum_{i=1}^{h} (\ln x_i - \ln x_{i-1})^2$ |

## Scoring (step 12.2)
All scores are lower-is-better and returned per forecast (ADR-0072).

| Forecast | Score | Calibration check |
|---|---|---|
| Yes/no probability $p$ | Brier $(p-y)^2$, log score $-\ln p_y$ | CORP reliability diagram, MCB/DSC/UNC, resampling test |
| Distribution $F$ | log score $-\ln f(y)$ | PIT histogram, Berkowitz test on $z = \Phi^{-1}(F(y))$ |
| Quantile $q_\tau$ | pinball $(\mathbf 1[y<q]-\tau)(q-y)$ | |
| VaR and ES at level $\alpha$ | FZ0 | |

The CORP decomposition, with $\hat p$ the isotonic recalibration and $\bar y$ the event rate:

$$\text{MCB} = \bar S(p) - \bar S(\hat p), \quad \text{DSC} = \bar S(\bar y) - \bar S(\hat p), \quad \text{UNC} = \bar S(\bar y), \quad \bar S(p) = \text{MCB} - \text{DSC} + \text{UNC}.$$

The simulation study (`qrf study pillar12`, README Pillar 12 section) measures how many
resolved calls the calibration test needs, and what the Berkowitz test misses. Both feed the
minimum sample in the Pillar 12 pre-registration.

## Next step for the coordinator: the weekly logging command
Not built in 12.1 or 12.2, on purpose. A proposed shape for step 12.3:

1. `qrf ledger log` runs after the weekly `qrf refresh`. For each registered forecaster
   (Pillar 11 first) it computes the forecasts from the warehouse, builds `ForecastRecord`s
   with `created_at` = now (UTC), `data_through` = the last date used, `source_commit` = the
   current commit (refusing a dirty tree), and appends them.
2. `qrf ledger resolve` settles every forecast past `resolve_after` through a `RawStore`
   adapter that implements `SnapshotSource`. Sealed entries before `opens_on` are skipped and
   listed.
3. `qrf ledger verify` replays the file; CI runs it and `assert_append_only` against the
   ledger on `main`, so a pull request that edits an old entry fails.
4. The coordinator commits the new entries with the head hash in the commit message, pushes,
   and tags the head monthly (for example `ledger-2027-01`).

Open choices for the coordinator: where the file lives (proposed: `ledger/forecasts.jsonl` at
the repo root, so it is not mistaken for a generated report), and the `qrf ledger` subcommands
in `cli.py`, which is a shared file.
