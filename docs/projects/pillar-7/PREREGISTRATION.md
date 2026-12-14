# Pre-registration: carry, the forward-premium puzzle and momentum on public data

**Status:** draft written 2026-12-13, before any statistic in this study was computed on real
data. It becomes binding when the owner approves it and the coordinator tags the merge commit
`pillar7-preregistration`. Any later change is a new, dated section at the end; nothing above
it is edited.

Definitions and code: `docs/design/trend-carry.md`, `src/quant_research/trend/`, ADR-0030.

## 1. Questions
1. **FX carry.** Does a portfolio long the three highest-yielding and short the three
   lowest-yielding of nine major currencies earn a positive excess return after costs?
2. **Forward-premium puzzle.** Is the slope of the Fama (1984) regression of currency changes
   on the interest differential different from 1, the value uncovered interest parity implies?
3. **Bond carry.** On the US Treasury curve, does a duration-neutral portfolio long the
   maturities with the most carry and roll-down per unit of duration, and short those with the
   least, earn a positive excess return after costs?
4. **Momentum.**
   - (a) Cross-sectional: does a portfolio long the three currencies with the best past
     12-month excess return, and short the three worst, earn a positive return after costs?
   - (b) Time series: does a volatility-scaled trend portfolio across all 16 series earn a
     positive excess return after costs?

**Expected answers, stated in advance:**
- FX carry: positive but modest. The papers find it (Lustig, Roussanov and Verdelhan 2011;
  Menkhoff, Sarno, Schmeling and Schrimpf 2012), but nine developed currencies give a smaller
  spread than their 15 to 48, and the premium was weaker after 2008.
- Fama slope: below 1 and probably below 0. This is one of the most replicated results in
  international finance.
- Bond carry: weakly positive, with a large drawdown risk when the curve moves.
- Momentum: (a) weak or none (Menkhoff et al. 2012 find currency momentum concentrated in
  minor, illiquid currencies); (b) weak, because Pillar 4 already found single-asset trend rules
  on most of these series did not beat their benchmarks.

A null result will be reported as plainly as a positive one.

## 2. What has already been seen (disclosure)
This is not a fresh test of the past. Before this document was written:

- **Pillar 4** (ADR-0019) ran 546 single-asset timing rules on the nine currencies and on the
  2Y, 5Y, 10Y and 30Y Treasury indices, including time-series momentum with lookbacks of 21,
  63, 126 and 252 trading days. The development results, holdout A and the original currency
  holdout were all opened and published. The result was null. The 252-day rule is close to
  test H4b, so **H4b is largely a replication on overlapping data**, and is labelled so.
- **Pillar 4's currency trials earned carry** on every position, so the size of interest
  differentials and their effect on long/short currency returns over time has been seen in
  aggregate. No currency was ever ranked on its differential or on past returns, no bond
  maturity was ranked on carry, and no Fama regression was run.
- **Pillar 2 and the price-series study** published descriptive statistics (returns,
  volatilities, correlations) for these series.
- **Step 1 of this pillar** (PR #19) ran only on simulated markets. While writing this document,
  only each series' first and last dates were looked at.

The full-history results are therefore reported with this disclosure. The clean test is the
forward holdout in section 7.

## 3. Data (public only, ADR-0015; no new sources)
- **Currencies (9):** EUR, GBP, AUD, NZD, JPY, CHF, CAD, NOK, SEK against USD. FRED H.10 noon
  fixing, converted to USD per unit of foreign currency.
- **Short rates (ADR-0008, ADR-0016):**
  - daily: USD fed funds; GBP SONIA; EUR €STR from 1 Oct 2019;
  - monthly OECD averages: EUR call money before that date, and JPY, CHF, AUD, CAD, NOK (call
    money), NZD and SEK (3-month interbank).
- **Treasury indices (7):** the par-bond total-return indices at 2, 3, 5, 7, 10, 20 and 30 years
  (ADR-0017), built from the constant-maturity yields.
- **Yield curve:** FRED constant-maturity yields from 3 months to 30 years, for carry and
  roll-down.
- **Forward rates:** none are public. Under covered interest parity the forward premium equals
  the interest differential, which is what is used. CIP has failed since 2008 (Du, Tepper and
  Verdelhan 2018), so the forward-based quantities here are approximations. Every result says so.
- Live data: every result states its "data through" date and reproduces with the reader's own
  free FRED key.

## 4. Common rules
- **Decisions** at each month end (the last date of the month on which the market has a value).
  A decision at close t is filled at the next value (the `next_open` setting, ADR-0009; for
  one-value-a-day series it is the next day's value). Targets are held until the next decision;
  the engine re-trades to them daily, and those drift trades pay costs too.
- **What a signal may know** at decision t (`trend.carry.known_rate`): a daily rate's value on
  t; a monthly rate's previous-month average.
- **Engine:** the Pillar 4 weights engine. Cash and currency balances earn their short rates
  (accrual, ADR-0008). Costs one way: FX 1 bp, Treasury indices 2 bp (the `etf` rate, as in
  Pillar 4). Initial position all cash. Look-ahead checked by the engine's truncation check.
- **Eligibility:** an asset enters a decision only if it has a price on that date and, where
  the signal needs them, a known rate and a full lookback. Currencies drop out when their rate
  can no longer be accrued (ADR-0008 fill limits).
- **Measured:** the portfolio's monthly excess return over USD cash, net of costs. "Monthly"
  means from one decision fill to the next.
- **Primary statistic:** the mean monthly net excess return, with a Newey-West t-statistic,
  lags $L = \lfloor 4 (T/100)^{2/9} \rfloor$ for $T$ months. Two-sided p-value from the normal
  distribution.
- **Also reported, with no decision attached:** annualised Sharpe ratio, volatility, worst
  drawdown, annual turnover, total costs, and results before and after 2008-12-31.
- **Gross leverage limit:** the engine refuses any target above 4 (ADR-0009). If a target ever
  exceeds 4, the whole portfolio is scaled down to 4 at that decision. The number of decisions
  where this binds is reported. This can only happen in H4b.

## 5. Strategies and tests

### H1: FX carry (Lustig, Roussanov and Verdelhan 2011)
- **Signal** at t: the known differential $i^*_t - i_t$ against the USD rate.
- **Portfolio (headline, HML_FX):** equal weights $+1/3$ on the three highest differentials,
  $-1/3$ on the three lowest; zero net USD exposure, gross 2. Runs on every decision with at
  least 6 eligible currencies, so each leg always holds 3; on a decision with fewer, the
  portfolio holds cash and that month is excluded from the test.
- **Test:** $H_0$: mean monthly net excess return of HML_FX = 0.
- **Reported alongside, no decision:** the dollar factor DOL (equal weight long every eligible
  currency against USD); rank weights on all eligible currencies (`rank_weights`); returns
  gross of costs and at 2x and 3x costs.

### H2: The forward-premium regression (Fama 1984)
- For each currency and month, $\Delta q_{t+1} = a + b\,fp_t + e_{t+1}$:
  - $q$: log USD price of the currency at the decision dates;
  - $fp_t = (i_t - i^*_t)\,\tau_t$: the forward discount under CIP, from rates known at t;
    $\tau_t$ the month's year fraction.
- **Headline:** the pooled slope across all eligible currency-months, with Driscoll-Kraay
  standard errors (Newey-West across months on the cross-sectional sums, same lag rule). These
  allow for the common dollar shock that makes the currencies' errors correlated.
- **Test:** $H_0$: $b = 1$ (uncovered interest parity).
- **Reported alongside, no decision:** each currency's own slope with its Newey-West standard
  error and the tests of $b = 1$ and $b = 0$; the pooled slope before and after 2008-12-31.

### H3: Bond carry and roll-down (Koijen, Moskowitz, Pedersen and Vrugt 2018)
- **Signal** at t for maturity $n$: carry and roll-down per unit of duration over one month,
  $C_n / D_n$, with $h = 1/12$, $C_n = (y_n - r_f)\,h + D_{n-h}\,(y_n - y_{n-h})$, par-bond
  durations, and $y_{n-h}$ interpolated on the same day's curve (`trend.bonds`). $r_f$ is the
  fed funds rate on t. It is common to every maturity, so it does not change the ranking.
- **Portfolio:** with $n$ eligible maturities, $k = \lfloor (n - 1)/2 \rfloor$ (3 when all
  seven are eligible). Long the $k$ with the highest $C_n / D_n$ and short the $k$ with the
  lowest. Each position has weight $\pm 1/(k\,D_n)$, so each leg has a duration of 1 year and
  the portfolio is duration-neutral. The net cash position earns or pays fed funds.
- **Test:** $H_0$: mean monthly net excess return = 0.
- **Reported alongside, no decision:** rank weights scaled to duration-neutral; each
  maturity's average rank; costs at 0x, 2x and 3x.

### H4a: Cross-sectional currency momentum (Menkhoff, Sarno, Schmeling and Schrimpf 2012)
- **Signal** at t: each currency's cumulative excess return (spot change plus carry accrued at
  the known rates) from decision t-12 to decision t-1. The most recent month is skipped.
- **Portfolio:** as H1 (top 3 long, bottom 3 short, equal weights), on every decision with at
  least 6 currencies having a full 12-month lookback.
- **Test:** $H_0$: mean monthly net excess return = 0.
- **Reported alongside, no decision:** rank weights; no-skip version (months t-12 to t).

### H4b: Volatility-scaled time-series momentum (Moskowitz, Ooi and Pedersen 2012)
- **Universe:** the 9 currencies and the 7 Treasury indices; up to 16 assets.
- **Signal** at t: the sign of each asset's excess return over the past 12 months (decision t-12
  to t; currencies include carry, indices are net of fed funds).
- **Weight:** $w_i = \operatorname{sign}(r_{i}) \cdot 0.40 / (N_t\,\hat\sigma_{i,t})$. Here
  $\hat\sigma$ is the EWMA volatility of daily excess returns (centre of mass 60 days, annualised
  over 261 days, at least 60 days of data), and $N_t$ the number of eligible assets.
- **Test:** $H_0$: mean monthly net excess return = 0.
- **Labelled** a partial replication of Pillar 4 (section 2).
- **Reported alongside, no decision:** the currency-only and bond-only portfolios.

## 6. Decision rules
- Five headline tests: H1, H2, H3, H4a, H4b. A test rejects if its **Holm-adjusted p-value is
  below 0.05**, adjusting across all five.
- The adjusted and unadjusted p-values are both reported.
- Nothing in sections 4 and 5 is tuned: no other lookback, quantile, volatility target,
  rebalancing frequency or sample is tried for a headline result. Anything run beyond the
  "reported alongside" lists is labelled exploratory.

## 7. Periods and the forward holdout
- **Full history:** from each test's first eligible decision to the last decision on or
  before 2026-11-30, with that month's return ending at the December 2026 decision. The OECD
  monthly rates of seven currencies end earlier than their prices, so those currencies can drop
  out of the last months; the "data through" date of each test is reported.
- **Freeze:** when the full-history results are committed, the code and this document are
  frozen in a commit tagged `pillar7-full-history`. Nothing in sections 4 to 6 changes after it.
- **Forward holdout:** every return from the first decision on or after 2027-01-01. It is
  opened **once, not before 2029-01-01** (at least 24 monthly returns), in a commit tagged
  `pillar7-holdout-opened`, and reported unchanged, whatever it shows.
- **Holdout reading:** 24 months is too few for a significance test to have power. For each
  headline test the holdout reports the mean return (or slope), its t-statistic and whether it
  has the same sign as the full-history estimate. No p-value threshold is applied.

## 8. Checks before any real data (already done in step 1)
Known-answer tests on simulated markets (ADR-0006): the Fama slope is recovered at $b = -1$, 0
and 1; the tercile carry premium matches its known value; momentum earns a premium only when
trends exist; volatility scaling hits its 40% target; carry and roll-down is exact for
zero-coupon bonds on a static curve. Step 3 adds a known-answer test for the pooled
Driscoll-Kraay regression before it is run on real data.

## 9. What will be published
A README section generated from the results (no hand-typed numbers), charts in light and dark,
tables of every headline and "reported alongside" number, and this document. Any deviation is
listed below in a dated section, with the reason.

## Deviations

### 2026-12-13: clarifications made before H1 or H2 was run
These settle details the plan above left open. They were written after the tag and before any
H1 or H2 statistic was computed. Before writing them, only each series' first and last dates
had been looked at, and the code had been run on simulated data only.

1. **Pooled Fama regression (H2).** Each currency gets its own intercept (currency fixed
   effects), so the slope comes from movements over time, as in Fama's per-currency
   regressions. Driscoll-Kraay errors use the Bartlett kernel with the section 4 lag rule
   applied to the number of months, and no small-sample correction. A currency-month enters
   when the currency has a fixing at both decisions and a known rate at the first.
2. **End of the full history.** The OECD monthly rates of all seven currencies that use them
   stop on 2026-10-01, the same day. After that only three currencies have a rate, fewer than
   the six H1 needs, so the FX market ends on 2026-10-01. The last complete month runs from
   the August 2026 decision's fill to the September decision's fill. Data through 2026-10-01.
3. **Start of the full history.** A currency starts on the first date it has both a fixing and
   a short rate. With the one-month lag on monthly rates, H1 has six eligible currencies from
   the August 1985 decision (JPY's rate starts in July 1985).
4. **Calendar.** The nine fixings share one calendar (the union of their dates). A fixing
   missing on a date others have is carried forward for at most 5 days.
5. **Momentum lookback (H4a), for step 5.** "Decision t-12 to decision t-1" is applied as
   written: the log excess-return index at decision t-1 minus its value at decision t-12.

### 2026-12-13 (b): clarifications made before H3 was run
These were written before any H3 statistic was computed. Before writing them, only the first
and last dates of the Treasury indices and yields, and whether the indices have gaps, had been
looked at. No carry signal had been computed on real data.

1. **Curve.** The constant-maturity yields at 3 months and at 2, 3, 5, 7, 10, 20 and 30 years,
   on the decision date. A missing point is skipped: $y_{n-h}$ is interpolated linearly
   between the nearest maturities that day has, and never extrapolated.
2. **Eligibility.** A maturity enters a decision when its index has a price, its own yield
   exists, and $y_{n-h}$ can be interpolated. So the 2-year needs the 3-month yield (from
   1981-09-01) and the 20-year needs its index (from 1993-10-01).
3. **Durations.** $D_n$ (signal and weights) is the par-bond modified duration of maturity $n$
   at $y_n$. $D_{n-h}$ in the roll-down is that of maturity $n - h$ at $y_{n-h}$, as in
   `trend.bonds.carry_rolldown`.
4. **Start.** The portfolio holds positions on decisions with at least three eligible
   maturities ($k \ge 1$); other months are excluded from the test.
5. **Costs and rates.** Treasury indices pay 2 bp a side (the `etf` rate in
   `config/backtest.yaml`, as in Pillar 4). $r_f$ is fed funds on the decision date. Both
   yields and $r_f$ are used as decimals per annum.
6. **Rank weights (reported alongside).** Rank weights on all eligible maturities with the
   longs summing to 1 and the shorts to -1, each divided by its $D_n$, so each leg has a
   duration of 1 year.

### 2026-12-13 (c): clarifications made before H4a or H4b was run
These were written before any momentum statistic was computed. Only date ranges, already
reported above, had been looked at.

1. **Excess-return index.** For each asset, the daily log growth of one unit held, minus the
   log growth of USD cash, accrued as the engine accrues it (currencies earn their own short
   rate; Treasury indices are total returns). Cumulated from the asset's first date. Trailing
   returns, volatility and the H4b signal all use this index.
2. **H4a lookback.** The index at decision t-1 minus its value at decision t-12 (eleven months
   of returns), as written in section 5 and in clarification 5 of 2026-12-13. A currency is
   eligible when it has a price at t and an index value at t-12. The no-skip version reported
   alongside uses t-12 to t.
3. **H4b market.** The nine currencies and seven indices share one calendar (the union of their
   dates); a value missing on a date others have is carried for at most 5 days. The market ends
   with the FX market on 2026-10-01, when the OECD rates stop, so the bond indices also lose
   October and November 2026.
4. **H4b eligibility and volatility.** An asset is eligible at t when it has a price, an index
   value at t-12 and at least 60 daily returns for the EWMA volatility. $N_t$ counts eligible
   assets. The volatility uses daily excess returns over the market's calendar, including days
   carried forward (zero return on those days).
5. **H4b leverage.** When the gross weight exceeds 4 at a decision, every weight is multiplied by
   4 / gross. The number of decisions where this happens is reported.
6. **Costs.** Currencies 1 bp and indices 2 bp a side, as in H1 and H3.
