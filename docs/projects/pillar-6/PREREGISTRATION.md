# Pre-registration: pairs and relative value on public data

**Status:** draft, 2026-12-11, revised 2026-12-12 (stop-loss comparison added). It becomes binding when it is merged and tagged
`pillar6-preregistration`, before any real-data statistic of the study exists. Any later
change is a new, dated section at the end; nothing above it is edited.

## 1. Question
Do standard pairs and relative-value rules (the distance method, OU s-score rules with static or
Kalman hedge ratios, and copula rules) earn a positive return over cash on Treasury curve
butterflies and major currency pairs, once we allow for (a) realistic timing and costs, (b) the
number of pairs and settings tried, and (c) periods never used to design or select them?

**Expected answer, stated in advance:** few or none survive. Pairs-trading profits in equities
fell sharply after the early 2000s (Do and Faff 2010), FX pairs are known to drift apart, and
Treasury relative-value trades are small after costs (Chua, Koh and Ramaswamy 2004). The
simulation studies in this pillar also showed low power on short windows and a weak half-life
filter. A null result will be reported as plainly as a positive one.

**Disclosure:** Pillar 4 already ran single-asset timing rules on the same Treasury indices and
currencies, through November 2026. No pairs, butterfly or copula rule has been run on any of
this data before this document was tagged.

## 2. Data
- **Treasury yields:** H.15 constant-maturity yields DGS2, DGS3, DGS5, DGS7, DGS10, DGS20,
  DGS30 (Federal Reserve, via FRED). Used for butterfly signals and weights.
- **Treasury returns:** the par-bond total-return indices UST2Y_TR ... UST30Y_TR built from those
  yields (ADR-0017, ADR-0025). Used for profit and loss.
- **Currencies (9):** EUR, GBP, AUD, NZD, JPY, CHF, CAD, NOK, SEK against USD, H.10 noon fixing,
  as USD per unit of foreign currency. Short rates per ADR-0008 for carry and cash.
- **30-year exclusion:** DGS30 is not a market yield from 2002-02-19 to 2006-02-08 (a >25-year
  average, then the 20-year yield plus a published extrapolation factor). Any butterfly that
  uses the 30-year uses data from **2006-02-09** only.
- **20-year gap:** DGS20 is used from 1993-10-01 (it was not published from 1987 to 1993).
- **EUR/CHF floor:** no EUR/CHF trading period whose formation window or trading period
  overlaps the Swiss National Bank floor, **2011-09-06 to 2015-01-15**.
- **Periods.** Trading happens in half-years (1 January to 30 June, 1 July to 31 December).
  - **Development:** every trading half-year that ends on or before **2019-12-31**.
  - **Holdout A:** 2020-01-01 to the last date in the warehouse when it is opened.
  - **Holdout B (forward):** from the day after holdout A's last date; frozen when holdout A is
    opened and opened on or after **2027-12-01**, as for Pillar 4.
- An asset (butterfly or pair) starts trading in the first half-year preceded by 756 trading
  days of complete data for every leg (and, for FX, its short rates). Each asset ends on its
  last date with complete data (monthly OECD rates end earlier than prices; Pillar 4 handled
  the same issue with per-asset end dates).
- Live data: results state their "data through" date and reproduce with the reader's own free
  FRED key.

## 3. Assets
**Treasury butterflies (8):** contiguous (2, 3, 5), (3, 5, 7), (5, 7, 10), (7, 10, 20),
(10, 20, 30); classic (2, 5, 10), (5, 10, 30), (2, 10, 30). Wings first and last, belly in the
middle.

**FX short list (6 pairs), chosen now for economic reasons:** AUD/NZD and AUD/CAD and NZD/CAD
(commodity currencies), NOK/SEK (Scandinavian), EUR/GBP (European neighbours), EUR/CHF (safe
haven, floor excluded). In each pair the first currency is y and the second is x.

**FX full screen (36 crosses):** every pair of the nine currencies. In each formation window,
Engle-Granger (y on x, y = the currency that comes first in the order EUR, GBP, AUD, NZD, JPY,
CHF, CAD, NOK, SEK) is run on all 36; pairs with Holm-adjusted p < 0.05 trade in the following
half-year. If none pass, the arm holds cash for that half-year.

## 4. Formation and signals
**Formation window:** the 756 trading days before each trading half-year. Everything estimated
on it (hedge ratios, normalisation, copulas, PCA weights, Kalman noise) is fixed for the
half-year, except the Kalman filter, which keeps updating its predicted hedge ratio day by day
from data up to the day before. Every position is closed at the end of its half-year.

**Spreads.**
- FX: y_t = log USD price of currency y, x_t likewise.
  - *Static hedge:* OLS of y on x over the formation window gives alpha, beta.
  - *Kalman hedge:* noise levels by maximum likelihood on the formation window, then the filter
    runs on through the half-year; day t uses the prediction from data up to t - 1.
  - Spread s_t = y_t - alpha - beta x_t.
- Curve: butterfly yield b_t = w . y_t, with w = PC1- and PC2-neutral weights from a PCA of
  daily yield changes over the formation window (belly weight 1, `butterfly_weights`).

**Rules (signal at close t, from data up to t).**

| # | Rule | Applies to | Definition | Grid | Trials per asset |
|---|---|---|---|---|---|
| 1 | Distance (Gatev et al. 2006) | FX, curve | FX: d_t = (y_t - y_0) - (x_t - x_0) with 0 = formation start (implicit hedge ratio 1); curve: d_t = b_t. Open when abs(d_t - m) > 2 sd (m, sd from the formation window); close when d_t crosses m | none | 1 |
| 2 | OU s-score (Avellaneda and Lee 2010) | FX (static and Kalman spread), curve (b_t) | AR(1) on the last 60 days of the spread, raw OLS; s = (spread - mean) / sigma_eq; no score if the half-life exceeds 30 days; open at abs(s) > open, close when s crosses back inside 0.5 | open {1.25, 2.0}; FX hedge {static, Kalman} | FX 4, curve 2 |
| 3 | Copula (Liew and Wu 2013) | FX | fit the five families to formation-window daily log returns of y and x, keep the lowest AIC; ECDF marginals from the formation window; open +1 when h(u given v) < e and h(v given u) > 1 - e, -1 in the mirror case; close when h(u given v) crosses 0.5 | e {0.05, 0.10} | 2 |

Positions: +1 = long the spread (long y, short beta x; for the curve, long the belly, short the
wings, so the position gains when b falls). The rule closes before it can reverse; a reversal
needs a later signal. A missing signal closes the position.

**Trials:** FX short list 7 per pair x 6 = 42; FX screen 7 (each rule applied to every
selected pair, equal-weighted); curve 3 per butterfly x 8 = 24. **73 in total.** Every trial is
run and reported, whatever its result. These 73 are the trials searched over in H1 to H4.

**Stop-loss twins (for the comparison in H6 only).** Each of the 73 trials is also run with a
stop-loss, giving 73 twins that are identical except for one extra exit:
- Stop variable z: the s-score s itself for rule 2; for rules 1 and 3, the spread standardised
  by the formation-window mean and standard deviation, (d_t - m) / sd for the distance rule and
  (s_t - m) / sd of the static spread for the copula rule.
- An open position is stopped out at the first close on which the spread has moved 4 standard
  units against it: in spread terms, a long spread (bet that the spread rises) stops at
  z <= -4 and a short spread at z >= +4. For the curve, +1 (long belly) is a short position in
  b, so it stops at z >= +4. For the distance and s-score rules this is the side the trade was
  opened on; the copula rule opens on returns, so its spread can sit on either side at entry,
  and the stop is still set by the direction of the position. The level is twice the distance
  rule's entry and twice the higher s-score entry.
- After a stop, no new position in the same direction until the rule's own close condition has
  been met once (s back inside 0.5, d crossing m, h(u given v) crossing 0.5), so a stopped trade
  is not reopened the next day.
The twins are not trials in H1 to H4 and are never used to choose what goes to holdout A.

## 5. Execution
- Weights engine, `next_close` fills (FX fills at the next fixing), as in Pillar 4 (ADR-0009).
- **FX weights:** long y and short beta x, scaled to gross 1: w_y = p / (1 + abs(beta)),
  w_x = -p beta / (1 + abs(beta)), p the position. The distance and copula rules use the static
  beta for sizing. Balances earn their short rates (carry), cash earns the USD rate.
- **Curve weights:** index weight proportional to w_i / D_i, D_i the modified duration of a par
  bond of maturity i at its formation-end yield, scaled to gross 1, so the position's profit is
  close to minus a constant times the change in b. Fixed for the half-year.
- **Costs, one way:** FX 1 bp of notional (ADR-0009). Treasury indices: 0.5 bp of yield times
  duration for 2 to 10 years and 1 bp of yield for 20 and 30 years (older, less liquid bonds),
  at a 4% yield: 2y 1.0, 3y 1.4, 5y 2.2, 7y 3.0, 10y 4.1, 20y 13.7, 30y 17.4 bp of notional.
  Swept at 0x, 1x, 2x, 3x. The same costs apply to the stop-loss twins.
- **Engine check:** a random 10% of the 73 trials and, separately, 10% of the twins (seed 2026)
  are re-run on the loop engine; the largest NAV gap is reported.

## 6. What is measured
- **Return** of a trial, per day: excess return over cash (the strategies are market-neutral,
  so the benchmark is cash). Days without a position earn cash, an excess return of zero.
- **Primary statistic:** annualised Sharpe ratio of daily excess returns over the trial's
  trading half-years in the period.
- Also: number of round trips, average holding days, share of days in a position, turnover,
  hit rate.
- **Descriptive, not tests:** per formation window, the share of short-list pairs passing
  Engle-Granger at 5% and Johansen (restricted constant) at rank 1; the PCA share of the first
  three curve factors; the distribution of fitted half-lives; the copula family chosen; Kalman
  against static hedge within the same rule.

## 7. Tests (development period, then once on holdout A)
Three families: curve (24 trials), FX short list (42), FX screen (7).

| ID | Question | Method | Decision rule |
|---|---|---|---|
| H1 | Does any trial beat cash, allowing for the search? | Hansen SPA (consistent p-value) per family; stationary bootstrap, 1,000 reps, seed 2026; Holm across the three families | reject "no trial beats cash" at Holm-adjusted p < 0.05 |
| H2 | Which trials survive? | Romano-Wolf StepM (FWER 5%) and BHY haircut Sharpe (FDR 5%) per family | survivors listed |
| H3 | Is the best trial's Sharpe more than luck? | Deflated Sharpe of the best trial per family; N = effective trials (participation ratio); V[SR] across the family | DSR >= 0.95 |
| H4 | Does picking the best rule in sample work out of sample? | PBO by CSCV (S = 16) per family | report PBO; above 0.5 means picking the best in sample is worse than a coin flip |
| H5 | How much do costs matter? | Cost sweep on all trials | share of trials with a positive Sharpe at 0x, 1x, 2x, 3x |
| H6 | Does a stop-loss help? | Per family, the equal-weighted average of the 73 trials against the same average of their twins: Ledoit and Wolf (2008) test of the Sharpe difference, circular block bootstrap, block length 10 days, 1,000 reps, seed 2026; Holm across the three families. Also, per trial, Sharpe(twin) minus Sharpe(trial), and both arms' maximum drawdown, worst round trip and number of stops | stop-loss changes the Sharpe if Holm-adjusted p < 0.05 (two-sided); report the sign and the per-trial differences either way |

Each formation window already re-estimates everything on past data only, so every trading
return is out of sample for the fitted parameters; H1 to H4 address the choice of rule and
settings.

**Holdout A (opened once, after every development result is committed):** in each family, the
H2 survivors (or, if there are none, the trial with the highest development Sharpe) and the
equal-weighted average of all trials in the family are run on holdout A, each next to its
stop-loss twin. Result: Sharpe with a 95% confidence interval (Lo 2002) for each, and the H6
test repeated on the two family averages. Committed unchanged, whatever it shows, in a commit tagged
`pillar6-holdout-a-opened`. Holdout B is frozen in the same commit and opened on or after
2027-12-01 with the same selections.

## 8. What will be published
README section generated from the results (no hand-typed numbers), the full trial table
(parameters and statistics, with each trial's stop-loss twin beside it), charts in light and dark, and this document. Any deviation from
this plan is listed in a dated "Deviations" section below, with the reason, written before the
affected step is run.

## 9. Details fixed while writing the code (before the tag)
The study code (`studies/pillar6_real*.py`, `pairs/halfyear.py`) was written and tested on
simulated data before this document was tagged. These details were not spelled out above and
are fixed here; none was chosen after seeing a real-data statistic.

1. **Butterfly PCA:** on the daily yield changes of the butterfly's own three tenors over the
   formation window, first two components; the weights are then PC1- and PC2-neutral.
2. **Bond costs:** the cost rule in section 5 uses each leg's modified duration at the
   formation-end yield, fixed for the half-year (the same durations as the weights). The 4%
   figures in section 5 are examples.
3. **End of a half-year:** the target is flat from the second-to-last trading day's close, so
   with `next_close` fills every position is closed by the half-year's last close and no
   return spills into the next half-year or period.
4. **Family matrices:** one column per trial on the union of the family's trading days; a day
   outside a trial's own half-years counts as cash (excess return 0). A trial's own Sharpe
   ratio uses only its own trading days.
5. **Trials that never trade** have zero variance; they cannot beat cash and are left out of
   SPA/StepM, the effective number of trials and the deflated Sharpe ratio, and the number
   left out is reported.
6. **Ledoit-Wolf test:** the standard error on the data uses a Bartlett (Newey-West) kernel
   with lag 10; on each bootstrap sample it uses the block estimator that matches the circular
   blocks (Goetze and Kuensch 1996).
7. **FX screen:** "equal-weighted" is the average of the selected pairs' daily excess returns.
   The EUR/CHF floor exclusion applies in the screen too. Pairs need the same 756 days of
   complete data as the short list.
8. **Windows that reach back:** the 60-day s-score window and the Kalman spread on the first
   trading days use formation-window data (all before the day in question). The Kalman filter
   starts from a diffuse prior at the formation start and skips its first 20 days.
9. **FX dates:** a pair's history starts where USD and both currencies have short rates and
   ends at the earliest last date of those rates.
10. **Engine check:** 10% of 73 rounds to 7 trials and 7 twins.

## Deviations

### 2026-12-13, before the development run: pair calendar
The first development run stopped while loading data, before any return or statistic was
computed: a two-currency market built on the union of both currencies' fixing dates had a gap
on the few days the H.10 release has one currency but not the other (AUD/NZD 9 days, AUD/CAD
13, NZD/CAD 22, NOK/SEK 2, EUR pairs none; almost all in 1971 to 1973, before any of these
pairs can trade). A pair's calendar is now the days on which both currencies have a fixing,
which is what section 2's "complete data for every leg" already requires. No rule, setting,
period or test changes.

### 2026-12-13, after the first development run: family matrices
The development results committed in `e95a811` were produced by the registered code, but that
code broke section 9, item 4: each family's daily matrix ran over the trading days of all three
families, not its own. The curve family starts in 1973 and was unaffected; the FX short list
(first trading day 1978-07-03) and the FX screen (1977-01-03) got about five years of leading
zero days. That changes the inputs of SPA/StepM (H1, H2), the effective number of trials in H3,
PBO (H4) and the family averages in H6 for the two FX families. Per-trial Sharpe ratios, BHY,
the best trial and H5 use each trial's own days and are unaffected.

I found it after seeing the first results, by checking the reported family start dates
against the trading dates in `trials.csv`; it is a bug against the written plan, not a choice.
The code now follows item 4, a test checks it, and the development run is repeated with no
other change. Both sets of results stay in the git history, and the README shows the headline
test results from both runs side by side.

Correction, same day, after the rerun: the curve family was affected too, though only a little.
The all-families calendar also held FX fixing days on which the bond market was closed, so
the curve matrix had some extra zero days; its SPA p-value moved from 0.126 to 0.139. The
statement above that it was unaffected was wrong.

### 2026-12-25, before holdout A is run again: consistency tolerance and a start marker
A first attempt to open holdout A (`qrf study pillar6-holdout`, run once on 2026-12-25 from
commit `d19ffdb`) stopped in the development re-check. The full-history daily trial returns
had been computed in memory, but no holdout statistic was computed, and nothing about the
holdout period was printed, written or seen. The step re-runs every trial on the full history and
requires each trial's development Sharpe ratio to equal the committed one within 1e-9. The four
NOK/SEK Kalman trials (both s-score entries, each with its stop-loss twin) differed by about
1.8e-8; every other NOK/SEK series matched. The data files have the same SHA-256 hashes as in
the development run's manifest, the study code and package versions are unchanged since that
run, and the difference is the same on development dates alone, in one process or a process
pool, and in the checkout that produced the committed results. The suspected cause is a change
in the system maths library under Python moving the Kalman maximum-likelihood fit very slightly.
It is not information from the holdout period.

Changes, made before the step runs again:
1. The consistency tolerance becomes 1e-6 (annualised Sharpe units). A gap of that size cannot
   change any test or selection, and a real leak or code change would be far larger.
2. Every per-trial gap is written to `reports/pillar6/holdout/consistency_gaps.csv` (pass or
   fail), and the summary records the largest gap, the tolerance and how many trials exceed
   the old 1e-9.
3. A `STARTED` marker (commit and UTC time) is written to `reports/pillar6/holdout/` before
   any computation, and the step refuses to run if it exists, so a run that crashes partway
   can never be quietly repeated.

No rule, setting, period, selection or test changes. The holdout A definition in section 7 and
the holdout B freeze are as registered. The owner approved this change and a single new run
directly to the coordinator on 2026-12-25.
