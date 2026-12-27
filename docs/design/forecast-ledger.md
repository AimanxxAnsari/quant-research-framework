# Forecast ledger and calibration (Pillar 12)

Package: `src/quant_research/forecast/`. Decisions: [ADR-0070](../decisions/ADR-0070-pillar12-forecast-ledger-scope.md)
(scope), [ADR-0071](../decisions/ADR-0071-forecast-record-format.md) (record format),
[ADR-0072](../decisions/ADR-0072-scoring-conventions.md) (scoring conventions),
[ADR-0073](../decisions/ADR-0073-multi-observation-targets.md) (targets built from several observations),
[ADR-0074](../decisions/ADR-0074-ledger-commands-and-settlement.md) (ledger commands, h-day settlement, Treasury targets).

## Purpose
Keep an honest public track record of forecasts. Each forecast is logged when it is made,
with the code commit and the data it used, and is never edited. When the outcome is known it
is settled on the value first published and scored with proper scoring rules. Calibration
charts and scores then come from the ledger alone.

## Steps
| Step | Content | Status |
|---|---|---|
| 12.1 | Record format, hash chain, append-only ledger with sealed entries, first-published resolution; ADR-0070, ADR-0071 | PR #42 |
| 12.2 | Proper scores and calibration: Brier with CORP reliability and MCB/DSC/UNC, log score, PIT and Berkowitz, pinball, FZ0; seeded simulation study; ADR-0072 | PR #47; follow-up #55 (ADR-0073) |
| 12.3 | `qrf ledger verify / log / resolve`, raw-store adapter, Pillar 11 forecaster, CI check; ADR-0074 | this PR |
| 12.4 | Separate pre-registration of what is logged and scored, and the pass/fail rules (owner decision, 2026-12-25) | draft PR |
| 12.5 | First calibration write-up, generated from the ledger, after 3 to 6 months of resolved forecasts | later |

## Modules
| Module | Contents |
|---|---|
| `errors.py` | `LedgerError` family: `LedgerIntegrityError`, `SealedForecastError`, `DuplicateForecastError`, `ResolutionError`; `InvalidForecastError` |
| `records.py` | `Target`, `Horizon`, `ResolutionRule`, payloads (`ProbabilityForecast`, `QuantileForecast`, `DistributionForecast`), `ForecastRecord`, `ResolutionRecord`; all frozen and validated on construction |
| `chain.py` | `canonical`, `entry_hash`, `Entry`, `verify_lines(lines, expected_head)`, `assert_append_only(old, new)` |
| `ledger.py` | `Ledger(path)`: `state`, `append_forecast`, `append_resolution`, `resolved_pairs(today)`; `ensure_open`, the one sealed-date guard |
| `transforms.py` | `apply_transform`: `level`, `difference`, `pct_change`, `sum_sq_log_returns` (ADR-0073) |
| `raw_source.py` | `RawStoreSource`: every stored raw snapshot of a dataset, parsed, with its own hash |
| `runner.py` | `Forecaster` protocol, `log_forecasts` (idempotent), `resolve_due` (resolved, pending, sealed, failed) |
| `commands.py` | `qrf ledger verify / log / resolve`; `LEDGER_FILE`, the pre-registration tag guard |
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

## The weekly run (step 12.3)
After the coordinator's `qrf refresh`:

```bash
uv run qrf ledger resolve      # settle due forecasts from the raw store
uv run qrf ledger log          # log this week's forecasts (needs a clean tree and the tag)
uv run qrf ledger verify       # replay the chain and the rules
git add ledger/forecasts.jsonl && git commit -m "chore: weekly ledger run"   # then push
```

`--dry-run` shows what `log` or `resolve` would do without writing. The coordinator tags the
head monthly (for example `ledger-2027-01`). CI runs `qrf ledger verify --against` the tip of
`main`, so a pull request that edits or drops an existing entry fails.

| Forecaster | Target | Settled from | Transform |
|---|---|---|---|
| Pillar 11 GARCH(1,1)-N and Roll21, FX | h-day log return, N(0, V_h) | H.10 series as quoted (DEXUSEU, ...) | `sum_log_returns`, origin + next h |
| Pillar 11 GARCH(1,1)-N and Roll21, Treasuries | h-day par-bond log return, N(0, V_h) | raw H.15 yields (DGS2 ... DGS30) | `par_bond_sum_log_returns:M`, origin + next h |

The par-bond transform recomputes each daily index return from two consecutive raw yields
with the same function that builds the index, so no rebuilt index level is ever needed
(ADR-0074). On the real raw store it matches the clean-layer index return to 1.5e-15.
