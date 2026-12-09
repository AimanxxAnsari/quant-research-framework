# Pre-registration: does speculative positioning follow inventory surprises?

**Status:** written 2026-12-09 and tagged `pillar3-preregistration` before any statistic in
this study was computed. Before writing it, only the collectors' quality checks and the latest
week of each series had been looked at. Any later change is a new, dated section at the end.

## 1. Question
When EIA's weekly inventory report shows a larger build (or smaller draw) than usual for the
season, does managed money cut its net position in the following weeks, in WTI crude and in
natural gas?

**Expected answer, stated in advance:** a small negative effect in the first week after the
report, little or nothing after that, and weaker for gas than for crude. Managed money is known
to follow price trends; an inventory surprise moves prices on the day, so any effect on
positions should be quick and small. A null result will be reported as plainly as a positive one.

## 2. Data (all public domain, ADR-0024)
- **Positions:** CFTC disaggregated futures-only reports, WTI crude (067651) and Henry Hub natural
  gas (023651): managed money long and short, open interest. As of Tuesday.
- **Inventories:** EIA weekly US crude stocks excluding the SPR (WCESTUS1, thousand barrels) and
  Lower 48 working gas in storage (NW2_EPG0_SWO_R48_BCF, Bcf). Week ending Friday; published the
  next Wednesday (crude) or Thursday (gas).
- **Samples:** crude from the first COT report (2006-06-13); gas from the first week with five
  full prior years of storage data (2015). Both end at the last report in the warehouse when the
  study is run; the "data through" date is reported.

## 3. Variables
- **Net positioning** `net_k = 100 (MM_LONG - MM_SHORT) / OI` on COT date `T_k`, in percentage
  points of open interest; `dnet_k = net_k - net_{k-1}`.
- **Inventory surprise** `s_k`: the change in stocks in the EIA report published in the week
  after `T_k` (Wednesday `T_k + 1` for crude, Thursday `T_k + 2` for gas), minus the average
  change for the same week of the year (ISO week; week 53 uses week 52) over the five previous
  years. Units: million barrels (crude), Bcf (gas). Positive means a bigger build than usual.
- Timing: `s_k` is public before the position date `T_{k+1}`, so it can only lead `dnet_{k+h}`
  for h >= 1. Weeks with a missing report on either side are dropped, not filled.

## 4. Tests
For each market m in {crude, gas} and horizon h in {1, 2, 3, 4} (8 tests):

    dnet_{k+h} = a + b_{m,h} s_k + c dnet_k + e

OLS with Newey-West (HAC) standard errors, 4 lags. H0: b = 0, two-sided. **Holm correction
across all 8 tests at 5%.** The expected sign is negative; a significant positive b is reported
as such, not as support.

Also reported, not tested: the coefficient in percentage points of open interest per standard
deviation of the surprise, the R^2 of each regression, and a chart of the levels of net
positioning and inventory against the seasonal norm (context only: both are persistent, so a
levels correlation is not evidence).

## 5. What will be published
A README section generated from the results (no hand-typed numbers), charts in light and dark,
and this document. Any deviation from this plan is listed below with its date and reason.

## Deviations

### 2026-12-09: an implementation bug fixed after the first run
The plan says "same week of the year (ISO week)". The first run paired the ISO week number with
the calendar year, so a date such as Friday 1 January 2016 (ISO week 53 of 2015) was pooled
with late December 2016, which put a step in the seasonal norms at some year boundaries (seen as
a jump in the crude levels chart). The code now uses the ISO year with the ISO week, as written;
a test pins the boundary. Nothing else changed. Both runs (data through 2026-12-01):

| market | horizon | effect of 1 sd, first run | p (Holm), first run | effect of 1 sd, fixed | p (Holm), fixed |
|---|---|---|---|---|---|
| crude | 1 | -0.0844 | 0.3240 | -0.0849 | 0.3166 |
| crude | 2 | +0.0969 | 0.2115 | +0.0972 | 0.2048 |
| crude | 3 | -0.0055 | 1.0000 | -0.0051 | 1.0000 |
| crude | 4 | -0.0299 | 1.0000 | -0.0307 | 1.0000 |
| gas | 1 | +0.0609 | 1.0000 | +0.0582 | 1.0000 |
| gas | 2 | +0.1942 | 0.2115 | +0.1929 | 0.2132 |
| gas | 3 | +0.1250 | 0.9891 | +0.1231 | 1.0000 |
| gas | 4 | +0.0578 | 1.0000 | +0.0546 | 1.0000 |

The conclusion is the same in both: no test is significant after Holm correction.
