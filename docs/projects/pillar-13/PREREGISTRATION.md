# Pre-registration: do filtered volatility regimes improve a simple exposure rule?

**Status:** approved by the owner on 2026-12-25 (given to the coordinator), with the four open
choices settled as recommended: both like-for-like rule pairs (section 4), one Holm family of
32 tests (section 5), a forward holdout from 2027-12-01 (section 7), and the Pillar 12 ledger
target (section 7). The coordinator merges this document and tags `pillar13-preregistration`
before any real-data statistic is computed. Any later change goes in a new, dated section at
the end; nothing above it is edited.

**What was looked at before writing this:** the first and last date of each series below. No
return, regime probability or change point of real data has been computed in this pillar. All
methods were tested on simulated data only (steps 13.1 to 13.3, `qrf study pillar13`).

## 1. Question and expected answer
**Does a filtered two-state volatility regime improve a simple exposure rule over (i) a
volatility-threshold baseline and (ii) Pillar 11 vol targeting, on the 7 Treasury indices and
9 currencies?** (ADR-0080, owner decision 3.)

*Expected, stated in advance:* no. Ang and Timmermann (2012) find that regimes in financial
returns show up mostly in volatility. A GARCH forecast already tracks volatility, so a
regime-implied variance should add little over it. The simulation (step 13.3) showed that a
two-state model fitted to pure GARCH data still finds "regimes", and that the regime rules
only clearly win when the simulated market really switches. Even then, the gain of regime
targeting over GARCH-t targeting was a few hundredths of a Sharpe ratio, and it was negative on
pure GARCH data. A per-series bootstrap test usually cannot detect a difference that small, so
power is low. A null result is expected and will be reported as plainly as a positive one.

## 2. What has already been seen (disclosure)
This is not a fresh test of the past. Before this document was written:

- **Pillar 11** (pre-registered, tagged `pillar11-preregistration`) fitted nine volatility
  models to all 16 series and ran daily GARCH-t vol targeting on them. Its results are
  published in the README. In particular, GARCH-t targeting cut the volatility of volatility
  on every series, and it lowered the Sharpe ratio significantly (after Holm) on the 3, 5 and
  10-year Treasuries. Baseline (ii) below is exactly that rule, so its real-data performance
  is already known.
- **Pillar 7** ran FX carry, the Fama regression, bond carry and roll-down, and momentum on
  these currencies and Treasury indices.
- **Pillar 6** ran pair and cointegration tests on the Treasury curve and on FX pairs.
- **Pillar 4** (ADR-0019) ran 546 single-asset timing rules on the currencies and on the 2, 5,
  10 and 30-year Treasury indices. The result was null.
- **Pillar 2** and the price-series study published descriptive statistics (volatilities, fat
  tails, volatility clustering) for these series.

None of them fitted a regime model or a change-point model, or ran a volatility-threshold
rule. But general facts were known when this plan was written: volatility clusters in all 16
series, and volatility rose in 2008 and March 2020.

## 3. Data (public only, ADR-0015; no new sources)
The same 16 series, start dates and return definitions as the Pillar 11 pre-registration,
section 2:

| Series | Source | Start (first day used) |
|---|---|---|
| GBP, JPY, CHF, CAD | FRED H.10 noon rates | 1973-03-19 |
| AUD | same | 1983-12-12 |
| NZD | same | 1985-03-04 |
| SEK | same | 1992-11-19 |
| NOK | same | 1992-12-10 |
| EUR | same | 1999-01-04 |
| UST 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y | par-bond total-return indices from constant-maturity yields (ADR-0017) | first day of each series |

- **Returns:** daily log returns as stored, with no forward filling. Excess returns for the
  rules are the same as in Pillar 11: FX spot plus the foreign short rate minus the dollar
  short rate; bonds are total return minus the dollar short rate. Each rule's sample starts at
  the later of the first regime forecast and the first date with both short rates.
- **UST 30Y, 2002-02-19 to 2006-02-08:** treated as in the Pillar 11 deviation of 2026-12-13.
  The models run through the window, but rule returns dated inside it are dropped for every
  rule. The number of series does not change.
- **Data through:** the last date in the warehouse when the study is run, stated in the
  results. The results reproduce with the reader's own free FRED key and will move as new data
  arrives.

## 4. Models and rules
**Regime model (ADR-0081).** Two-state Gaussian Markov switching in mean and variance,
fitted by our own EM. Expanding window, first fit on the first 1,000 returns of each series,
then a refit every 21 trading days, with parameters frozen in between. States are sorted by
variance at every refit. The only input to a decision at the close of day t is the next-day
probability P(s_{t+1} | returns up to t), from parameters fitted on returns up to the last
refit at or before t. Smoothed probabilities are never used in a rule. A failed refit keeps
the previous parameters; if more than 5% of refits fail on a series, that goes in the
Deviations section.

**Rules.** Both pairs are registered, and each regime rule is tested only against its
like-for-like baseline (owner's approval, 2026-12-25). The weight is set at the close of day t and earned on day
t+1, with costs exactly as in Pillar 11, section 5 (FX 1 bp of notional; Treasuries 0.25 bp of
yield times modified duration; swept at 0x to 3x):

| Pair | Regime rule | Baseline |
|---|---|---|
| A (vs Pillar 11 vol targeting) | **Regime targeting:** $w_t = \min(4, \sigma^*/\hat\sigma_{t+1})$ with $\hat\sigma_{t+1}^2 = 252 \sum_j P(s_{t+1}=j \mid \mathcal F_t)(\sigma_j^2 + \mu_j^2)$ | **GARCH-t targeting**, as registered in Pillar 11 (same $\sigma^*$, cap and costs) |
| B (vs the volatility threshold) | **Binary regime:** $w_t = 1$ if $P(s_{t+1} = \text{turbulent} \mid \mathcal F_t) < 0.5$, else 0 | **Binary threshold:** $w_t = 1$ if the EWMA (lambda 0.94) variance forecast is at or below its expanding median (ADR-0082), else 0 |

$\sigma^*$ is the annualised volatility of the series' first 1,000 returns, as in Pillar 11.

## 5. Confirmatory tests
| ID | Question | Method | Decision rule |
|---|---|---|---|
| H1 | Does regime targeting change the net Sharpe ratio against GARCH-t targeting? | Per series: Sharpe(regime targeting) minus Sharpe(GARCH-t targeting) at 1x costs; stationary bootstrap of the paired daily returns, mean block 21 days, 2,000 reps, seed 2026; two-sided p-value (`vol.targeting.sharpe_difference`) | Holm across the family at 5% |
| H2 | Does the binary regime rule change the net Sharpe ratio against the binary threshold rule? | The same bootstrap, per series | Holm across the family at 5% |

**Family:** one Holm family of all 32 tests (16 series times H1 and H2), so the claim
"regimes help somewhere" pays for every place it could have appeared (owner's approval,
2026-12-25). Every test, and every sensitivity run in
section 6, is logged as a trial in the Pillar 4 trial log (ADR-0011).

Also reported per series and rule, without a test: annualised volatility, volatility of
volatility (63-day), skewness, maximum drawdown and the worst 1% day at matched volatility,
average turnover, average leverage, share of days at the cap, and the share of days invested
(binary rules).

## 6. Exploratory (reported, never called confirmatory)
- **Three states** (owner decision 4): H1 and H2 repeated with a three-state model, where the
  turbulent state is the highest-variance one and the binary rule is invested when
  P(highest-variance state) < 0.5.
- Costs at 0x, 2x and 3x.
- Regime targeting against EWMA targeting.
- Results split before and after 2008.
- **Change points, descriptive only** (owner decision 6): PELT break dates (penalty 3 ln T,
  ADR-0082) and BOCPD alarm dates for each series, set beside a fixed list of events written
  here in advance: the end of Bretton Woods (1973), the Volcker disinflation (1979 to 1982),
  the 1987 crash, the ERM crisis (1992), LTCM and the Russian default (1998), Lehman (2008),
  the euro crisis (2010 to 2012), the Swiss franc floor removal (2015-01-15), March 2020 and
  the 2022 rate rise. No test, no trading.
- Smoothed probabilities and Viterbi paths, for charts only.

## 7. Forecast ledger and holdout
- The next-day regime probabilities of every series are saved as a dated table under
  `reports/pillar13/` (origin date, probability per state, refit date, commit).
- **Pillar 12 ledger** (owner's approval, 2026-12-25). The ledger resolves a forecast against
  a published value (ADR-0071), and a hidden state is never published. So, for each series at
  each month end, the model logs a `probability` record for an observable event it implies:
  that realised volatility over the next 21 trading days will end above the series' expanding
  median of 21-day realised volatility. The record format and the resolution are agreed with
  the Pillar 12 worker before the first record is logged. This is outside the confirmatory
  tests in section 5 and changes none of them.
- **Full history:** each series from its start (section 3) to the "data through" date of the
  run, which falls before 2027-12-01. H1 and H2 above are judged on this period.
- **Forward holdout** (owner's approval, 2026-12-25): every rule return dated on or after
  2027-12-01, with the code and settings frozen at the tag. The regime model keeps refitting
  every 21 days on the expanding window exactly as in section 4. Any days between the
  full-history "data through" date and 2027-12-01 belong to neither period and are not
  reported.
- **When and how it opens:** once, **not before 2029-12-01** (about 500 daily returns per
  series), in a commit tagged `pillar13-holdout-opened`, and reported unchanged whatever it
  shows. Two years of daily returns give little power, so for each series and each of H1 and
  H2 the holdout reports the Sharpe difference, its 95% interval from the same bootstrap, and
  whether it has the same sign as the full-history estimate. No p-value threshold is applied.
  The full-history result is not a clean test because of the disclosure in section 2; the
  holdout is.

## 8. Checks already done on simulated data (steps 13.1 to 13.3)
- The filter and smoother match statsmodels `MarkovRegression` exactly at given parameters;
  EM recovers the parameters of the Pillar 5 regime generator; cutting the data after any day
  leaves the real-time probabilities for that day unchanged.
- PELT equals the unpruned optimal partitioning; BOCPD equals the closed-form conjugate
  predictive with a near-zero hazard.
- `qrf study pillar13` measured detection delays, regimes "found" in pure GARCH data, and all
  four rules above on markets with and without regimes.

## 9. What will be published
A README section generated from the results (no hand-typed numbers): per-series tables of the
tests and metrics, charts in light and dark, the change-point dates, the data-through date and
this document. Any departure from this plan goes in a dated "Deviations" section below, with
the reason.

## Deviations

### 2026-12-26: a rule with no variance (first run crashed; owner's decision)
**What happened.** The first real-data run, `qrf study pillar13-real` from commit `928be9b`
(started 2026-12-25 12:00, ended 14:20 GMT), crashed inside one series' worker before any
result was saved. No table, manifest or frozen holdout file was written, and no statistic of
any kind was printed or seen. The last lines of the traceback were:

```text
  File ".../studies/pillar13_real_run.py", line 180, in test_rows
    res = sharpe_difference(ra[m], rb[m], d.BOOT_BLOCK, d.BOOT_REPS, d.SEED)
  File ".../vol/targeting.py", line 124, in sharpe
    raise InvalidParameterError("returns have no variance")
quant_research.errors.InvalidParameterError: returns have no variance
```

The one thing it reveals about the data: in at least one series, a rule's net returns were
constant over a tested window. In practice this means a binary rule was out of the market on
every day of that window. The traceback does not say which series, rule or window.

**Why it is a deviation.** Section 5 does not say what happens when a rule's Sharpe ratio is
undefined.

**Decision** (owner to coordinator, 2026-12-26). A comparison in which either rule's returns
have no variance is recorded as "not computable": the difference, interval and p-value are
left empty and a reason column says why. It stays in the 32-test Holm family with p = 1, so
it can never count as significant and the family size does not change. The same rule covers
the rare case where the estimate exists but a bootstrap resample has no variance (a rule
invested on only a handful of days). The per-rule measures of a constant series (Sharpe,
skew, drawdown at matched volatility) are reported as "n/a". The same applies, with a note
in the results, to a measure a series cannot have for another reason: for example a rule
invested on very few days, scaled to 10% volatility, can show a day below -100%, which has no
drawdown. A failed full-sample fit (charts only) is noted rather than allowed to stop the
run. Nothing else in the design changes.

**Re-run.** The fix is in its own commit, made before the second run. That run is the one
reported. Every comparison it records as not computable is listed in the README section
(series, test, window and reason) and added below once the run has finished.

Also made before the second run, as a fuller reading of section 6 rather than a change to it:
"Costs at 0x, 2x and 3x" is now run as H1 and H2 repeated at each cost multiple with the same
bootstrap, logged as exploratory trials. The first version reported only the per-rule
metrics at those costs.

**What the second run found** (`qrf study pillar13-real` from `e21d275`, 2026-12-26 23:38 to
2026-12-27 01:00 GMT, results committed unchanged in `389b6b0`). Seven comparisons were not
computable, all because the two-state binary regime rule was never invested in the window:

| Series | Test | Window | Confirmatory |
|---|---|---|---|
| UST10Y | H2 | whole period | yes (p = 1 in the Holm family) |
| UST10Y | H2 | before 2008, 2008 on, costs 0x, 2x, 3x | no |
| EUR | H2 | before 2008 | no |

On UST10Y the two-state model, refitted in real time, gives the turbulent state a probability
of at least 0.5 on every day scored, so the binary rule is always out of the market.

### 2026-12-27: three-state weights in the descriptive columns (found after the second run)
**What happened.** In the run from `e21d275`, the turnover, average leverage, days at the cap
and days invested of the three-state regime rules (exploratory, `metrics.csv` rows with
`states = 3`) were taken from the two-state model's weights, because a lookup used the rule
name with " weights" or " turnover" appended, which the code did not recognise as a regime
rule. Their returns, Sharpe ratios, other measures and every test (H1, H2, X3-H1, X3-H2) used
the correct three-state returns. No two-state number and no confirmatory result is affected,
and the README does not show the affected columns.

**What was done.** The lookup is fixed in `e7747fa`, with a test that fails on the old code.
The committed results were not re-run or edited: the four columns above are wrong for the
`states = 3` rows of `reports/pillar13/real/metrics.csv` from this run and should be ignored.
Whether to re-run for them is the coordinator's and owner's call; the forward holdout will use
the fixed code.

**Owner's decision (to the coordinator, 2026-12-27): a full re-run.** Run 2 (from `e21d275`,
results in `389b6b0`) stays in git history. Run 3 is made once from the commit that adds this
paragraph, on branch `p13/rerun`, with the fixed lookup (`e7747fa`). Before it started, the
warehouse files' SHA-256 hashes were checked and are identical to run 2's manifest, so the
data are unchanged. The frozen holdout file is not re-frozen. The comparison of run 3 with
run 2 is recorded below once the run has finished.

**Run 3** (from `64c995b`, 2026-12-27 01:33 to 02:55 GMT, results committed unchanged in
`80d2ced`). Compared with run 2 file by file and cell by cell:
- Byte-identical: `tests.csv`, `trials.csv`, `refits.csv`, `sample.csv`,
  `change_points.csv`, `smoothed_monthly.csv`, `full_sample_fit.csv`. So every test,
  p-value, Holm p-value and interval is unchanged.
- `metrics.csv`: 324 cells changed, in 128 rows. These are exactly the `states = 3` rows (16
  series, two regime rules, four cost levels), in the four columns named above (turnover,
  average leverage, days at the cap, days invested). Every other column, including every
  Sharpe ratio, is identical.
- `forecasts/*.csv`: only the `commit` column changed (`e21d275` to `64c995b`); every
  probability and refit date is identical.
- `manifest.json`: only the creation time and the commit changed; the data hashes are the
  same.
- `holdout/forward_frozen.json` was not rewritten (the freeze keeps the first file).
- The README section changed only in the commit it names, and the charts are byte-identical.

### 2026-12-27: checks that tripped in the second run
- GARCH-t, the registered Pillar 11 baseline, failed on 224 of 595 refits for GBP, 215 of 595
  for JPY and 31 of 546 for UST30Y. These are the same counts, series by series, as Pillar
  11's registered run, which keeps the previous parameters after a failed refit; it is the
  baseline exactly as registered. The plan's 5% trigger in section 4 is about the regime
  model, whose highest failed-refit rate was 3.2% (three states, UST20Y).
- EWMA targeting (an exploratory baseline) was at the 4x cap on 11.9% of UST2Y days.
