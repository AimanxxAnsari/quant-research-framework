# Pre-registration: the Pillar 12 forecast ledger, what it scores and what counts as a pass

**Status:** approved by the owner on 2026-12-25 (given to the coordinator), with every choice
in section 8 as recommended. Pillar 12 gets its own pre-registration, separate from ADR-0070
(owner decision of 2026-12-25). The coordinator merges it and tags `pillar12-preregistration`. `qrf ledger log` refuses to write before that tag
exists, so no real forecast is logged and no real score exists before this plan is fixed. Any
later change is a new, dated section at the end; nothing above it is edited.

**What was looked at before writing this:**
- `qrf ledger log --dry-run` on the warehouse (data through 2026-12-04) fitted the two models
  below and printed the ids of the 96 forecasts it would log. Their values were not inspected
  and nothing was written.
- A plumbing check of the settlement code (step 12.3, not committed): one 22-day log return
  from 2026-10-01 for EUR, JPY and the 10-year par bond, computed from the raw store and from
  the clean layer, to confirm they agree (they do, to 1.5e-15). No forecast was scored.
- All scores and tests were tried on simulated data only (step 12.2, `qrf study pillar12`).

**Prior use of the data:** Pillar 11 compared nine volatility models on the full history of
these 16 series to December 2026. There, GARCH(1,1)-N had a significantly lower 1-day QLIKE
than the 21-day rolling mean (Roll21) in 11 of 16 series, and was never significantly worse
(Holm, README Pillar 11 section). That result is known, so the forward comparison below has a
stated expectation. Every forecast scored here is made after the tag, on data that did not
exist when this plan was written, so the forward test is clean.

## 1. Questions and expected answers
1. **Are the Pillar 11 density forecasts calibrated going forward?** Each forecast says the
   h-day log return is N(0, V_h), with V_h the model's variance forecast.
   *Expected, stated in advance:* roughly calibrated in the mean and variance at 1 day for
   GARCH-N, so most per-series Berkowitz tests do not reject. Normal errors understate fat
   tails, but the step 12.2 simulation showed the Berkowitz test looks only at the mean,
   variance and first-order autocorrelation of the normal scores, so it may not see that.
   Roll21 reacts late to volatility changes; with only two years of weekly forecasts it may
   or may not be rejected.
2. **Does GARCH-N beat the naive baseline going forward?** Mean log score of GARCH-N against
   Roll21 at 1 day. *Expected:* GARCH-N lower in most series, as in Pillar 11; few individual
   series significant with two years of weekly data.
3. **Are yes/no calls calibrated, and do they have skill?** For the Pillar 13 volatility-regime
   probability (once Pillar 13 is tagged) and the owner's optional calls. *No prior.*
4. **VaR and ES (Pillar 9):** see section 6; not confirmatory with weekly logging.

## 2. What is logged
| Source | Forecast | Series | Horizons | When | Starts |
|---|---|---|---|---|---|
| Pillar 11, GARCH(1,1) normal errors | h-day log return ~ N(0, V_h) | the 16 Pillar 11 series (9 currencies, 7 Treasury par bonds) | 1, 5, 22 published days | each weekly coordinator run | first run after the tag |
| Pillar 11, Roll21 (mean of the last 21 squared returns, times h) | same | same | same | same | same |
| Pillar 13, volatility-regime model | P(next-21-day realised variance > the series' expanding median of 21-day realised variance at the origin) | the Pillar 13 series | 21 published days | each month end | after `pillar13-preregistration` is tagged, by a dated addendum here before the first record |
| Pillar 9 | 97.5% VaR and ES of the equal-risk book | one book | 1 day | see section 6 | after `pillar9-preregistration` is tagged, by a dated addendum |
| Owner (optional) | yes/no calls with a stated resolution rule | any public series | stated per call | whenever made | after the tag |

- **Fitting:** each run refits each Pillar 11 model on the full history of each series up to
  its last published day (the origin). This differs from Pillar 11's 21-day refit schedule, on
  purpose: a weekly refit uses everything known at the time.
- **Records** follow ADR-0071, ADR-0073 and ADR-0074. Ids are
  `p11-<model>-<series>-<h>d-<origin>`. Each stream (model, series, horizon) gets at most one
  forecast per ISO week: a second run in the same week logs nothing, even if the data was
  refreshed in between. Logging is refused if the raw store already holds a date after the
  forecast's origin (the clean layer is behind), so no target value is public when a forecast
  is made.
- **Settlement:** the origin plus the next h dates the series publishes, each value at its own
  first release with its snapshot hash. FX: log change of the H.10 series as quoted. Treasuries:
  the par-bond log return recomputed from the raw H.15 yields (ADR-0074). Pillar 13: a
  `probability` record (ADR-0071) whose event is "sum of squared daily log returns over the
  origin and the next 21 published prices > threshold", the threshold being the series'
  expanding median of 21-day realised variance at the origin, written into the record as a
  number. The record format already supports this; no new field is needed.
- **A series whose fit fails** is skipped that week and listed by the command; nothing is
  back-filled later. Skipped weeks are reported.

## 3. Scores and tests (ADR-0072)
All scores are lower-is-better. Tests use 5% unless stated, with Holm within each family.

**Density forecasts (Pillar 11)**
| ID | Question | Statistic | Sample | Family |
|---|---|---|---|---|
| C1 | Is GARCH-N calibrated? | Berkowitz LR on the normal scores z = (y - 0)/sqrt(V_1), 1-day horizon, per series | settled 1-day forecasts, in origin order | Holm across 16 series |
| C2 | Is Roll21 calibrated? | same | same | Holm across 16 series |
| S1 | Does GARCH-N beat Roll21? | mean log-score difference, Diebold-Mariano with Newey-West variance (lag 0 at 1 day, weekly origins do not overlap), two-sided | same | Holm across 16 series |

- 5-day and 22-day horizons are **reported, not tested**: weekly 22-day forecasts overlap, and
  step 11.2 showed DM over-rejects on overlapping losses. Their mean log scores, PIT histograms
  and z-variance are shown.
- **Pooled across series** (descriptive only, because the 16 series move together): PIT
  histogram, mean log score per model, share of series with z-variance above 1.

**Yes/no calls (Pillar 13 and owner)**
| ID | Question | Statistic | Family |
|---|---|---|---|
| B1 | Calibrated? | CORP MCB resampling test, 999 redraws (`calibration.mcb_test`) | one test per source |
| B2 | Skilful? | Brier skill against the base rate of the settled sample, 1 - Brier / UNC = (DSC - MCB) / UNC (ADR-0072), with a 95% interval from a moving-block bootstrap over months (block 3 months, 2,000 draws, seed 2026) | one per source |

- The resampling test assumes outcomes are independent given the forecasts. Calls on
  different series in the same month are not, which makes the test reject too easily. So a
  source **fails** calibration only at p < 0.01; 0.01 to 0.05 is reported as "weak evidence".

## 4. Minimum samples before anything is read
| Forecast type | Minimum before the confirmatory read | About how long |
|---|---|---|
| Pillar 11 densities, per series, 1 day | 104 settled forecasts | two years of weekly runs |
| Yes/no calls, per source | 200 settled calls (step 12.2: one year of weekly calls flags an overconfident caller in 37% of simulated samples, 208 calls in 85.5%; `reports/pillar12/calibration_power.csv`) | about 13 months for Pillar 13 (16 series, one call each per month) |
| VaR and ES | see section 6 | |

- **When:** the confirmatory read happens once, at the first weekly run on or after
  **2029-01-31** at which every Pillar 11 series has 104 settled 1-day forecasts, and in any
  case no later than the first run on or after **2029-06-30**, with whatever has settled by
  then (counts per series reported; a series below 104 is tested if it has at least 52 and
  otherwise listed as "too few"). It is tagged `pillar12-first-read` and reported unchanged. Yes/no sources are read once at the first run
  after they reach 200 settled calls.
- **Before that:** the ledger is public and anyone can score it, but the repo shows only counts
  (logged, settled, pending, sealed, skipped). No score, PIT or test is computed or reported
  before the confirmatory read (section 8, choice 2).

## 5. Sealed holdout signals
- Signals inside a pre-registered forward holdout (Pillar 4 holdout B, Pillar 7, Pillar 10,
  Pillar 13, and any later one) may be logged as sealed entries with `opens_on` set to the
  earliest opening date registered in that pillar's own pre-registration. The dates are not
  restated here, so this plan can never disagree with them.
- The ledger refuses to resolve them, and scoring skips them, before `opens_on` (one guard,
  ADR-0070). After opening they are scored only as their own pre-registration says; Pillar 12
  adds no test on them and makes no forward-versus-backtest comparison of its own.
- Logging sealed signals is optional and decided per pillar by the coordinator; it changes no
  existing pre-registration.

## 6. VaR and ES (Pillar 9)
With weekly logging, a 97.5% one-day VaR has about 1.3 expected breaches a year, so no
coverage test or FZ0 comparison has useful power within this plan's horizon. Decided (section 8,
choice 1): option A.
- (A, chosen) Log Pillar 9's VaR and ES weekly for the record, report counts and mean FZ0
  against historical simulation descriptively, and run no test here. Pillar 9's own full-history
  backtest already answers the coverage questions.
- (B, not chosen) Log daily through a scheduled job. Enough breaches for tests in a few years, but it needs
  the data pipeline in CI (rejected once already, ADR-0070).
Pillar 9 needs a new `var_es` payload type (ES is not a quantile), added by its own
ADR before the first record.

## 7. What counts as a pass
| Item | Pass | Fail | Otherwise |
|---|---|---|---|
| GARCH-N calibration (C1) | no series rejects after Holm | 4 or more of 16 series reject after Holm | 1 to 3 reject: "calibrated except listed series" |
| Roll21 calibration (C2) | same rule | same rule | same rule |
| GARCH-N against Roll21 (S1) | pooled mean log score lower for GARCH-N and no series where Roll21 is significantly better | Roll21 significantly better in any series, or pooled mean higher for GARCH-N | "no clear winner" |
| Yes/no calibration (B1) | p >= 0.05 | p < 0.01 | "weak evidence of miscalibration" |
| Yes/no skill (B2) | interval above 0 | interval below 0 | "no detectable skill" |

These verdicts are reported as computed, in a README section generated from the ledger, whatever
they show.

## 8. Choices approved by the owner (2026-12-25, given to the coordinator)
1. **Pillar 9 VaR and ES** (section 6): logged weekly and reported descriptively (counts and
   mean FZ0 against historical simulation), with no test.
2. **Before the confirmatory read:** counts only (logged, settled, pending, sealed, skipped).
   No score, PIT or test is computed or shown earlier, so nobody (including us) can react to
   interim results, for example by changing the forecasters.
3. **Roll21 is kept** as a logged baseline next to GARCH-N, logged at the same moment, so the
   forward test says whether GARCH-N is useful and not only whether it is calibrated. 96
   records a week.
4. **Minimums and timing** as in section 4: 104 settled weekly forecasts per series and 200
   settled calls per yes/no source before testing; one read from 2029-01-31, at the latest
   2029-06-30; at that backstop a series with 52 to 103 settled forecasts is still tested, and
   one with fewer is listed as "too few". 200 follows the owner's "about 200"; the step 12.2
   simulation gives 85.5% power against an overconfident caller at 208 calls.

## 9. What will be published
- `ledger/forecasts.jsonl` (public, append-only, hash-chained), with monthly tags.
- At the confirmatory read: a README section generated from the ledger, the per-series tables,
  PIT histograms (light and dark), the verdicts in section 7, and the ledger head hash and tag
  it was computed from.

## Deviations
None yet.
