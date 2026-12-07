# Pillar 4: backtesting engine, validation toolkit and the popular-rules study

## Question
Do widely shared technical trading rules beat a passive benchmark once timing, costs and the
number of rules tried are taken into account? And can a one-person research stack answer that
honestly?

## Why it matters
Every systematic desk sees backtests that look good because many variants were tried.
Model-validation teams and portfolio managers need to separate skill from search: the
Deflated Sharpe Ratio, PBO and data-snooping tests are the standard tools, and a backtester
whose timing and costs are trustworthy is the prerequisite.

## What was built
1. **Two engines** on one set of conventions (ADR-0009, ADR-0010): a fast weights engine and a
   bar-by-bar loop engine that cannot look ahead. They agree to about 1e-14 on real data and
   match vectorbt where its conventions coincide.
2. **Look-ahead check**: every strategy is re-run on truncated data; a planted peek is caught.
3. **Validation toolkit** (ADR-0011): PSR, Deflated Sharpe with effective trials, minimum track
   record, PBO by CSCV, walk-forward, purged k-fold, CPCV, Harvey-Liu haircuts, Holm, BHY, SPA
   and StepM. Each reproduces a published example or a known answer.
4. **The study** (ADR-0012, ADR-0019): pre-registered and tagged before any result. Since the
   2026-12-07 deviations it runs on public data only: the eight close-only rule families, 507
   trials on four Treasury par-bond indices and nine currencies, with a development
   period to 2023-11-30, holdout A from 2023-12-01 and a frozen forward holdout B.
5. **Engine lab app** (ADR-0013): a local Streamlit page that runs any rule on the weights
   engine, the loop engine or both, with each engine's analysis side by side and a comparison,
   plus a read-only explorer of the study results. Runs from a clean clone on a synthetic market.

## Results
Generated numbers: [README, Pillar 4](../../../README.md#pillar-4-do-popular-trading-rules-survive-overfitting-correction).
At the rebuild (development to 2023-11-30; holdout A to 2026-12-03, currencies to 2026-10-01):
- **Development: a clear null.** No trial survives SPA (p = 0.75 bonds, 0.20
  currencies), StepM or BHY; the best trials' Deflated Sharpe ratios are 0.73 and 0.89, below
  0.95.
- **Holdout A, unseen assets.** No forwarded trial is on a bond index: with no
  survivors the registered rule forwarded the ten best development trials, all currencies. The
  unseen test is the walk-forward picks on the four bond indices: positive for 1 of 4,
  median active Sharpe -0.32.
- **Brent removed after holdout A was opened** (data terms, ADR-0020): development re-run on
  507 trials, holdout A rebuilt from saved returns; no frozen selection changed.
- **Currencies (already seen, so a replication only).** The ten forwarded currency trials fall
  from an average active Sharpe of 0.42 to -0.48; 3 of 10 stay positive.
- **Holdout B** selections are frozen in `reports/pillar4/holdout/forward_frozen.json`; it opens
  once, not before 2027-12-01.
- The first results (2026-11-26, vendor ETF prices) were withdrawn on 2026-12-05.

## What went wrong and how I found it
- A first planted look-ahead bug earned almost nothing, because the one-day fill lag moved the
  position past the return it peeked at. The fix made the test stronger, and it is a useful
  lesson: the most naive peek is defeated by realistic timing, so subtler ones matter more.
- vectorbt disagreed on leveraged portfolios: it never lets cash go negative. Found by reading
  its order records, not by guessing.
- The embargo in purged cross-validation started inside the purged rows and did nothing.
- A 2024 backtest failed on a 2019 gap in rate history it never used; rates now start at the
  backtest's start.
- The loop engine took 31 s for the filter rule on NZD's full history in the app. Profiling
  showed why: it asks the rule for a decision on every bar's history, so time grows with the
  square of the length. The reference engine stays as it is; the app has a first-year setting.
- The public-data rerun first crashed on a currency's start date: the lookup asked for short
  rates up to today, and AUD's rate source lags the US one by a day. It now stops at the period
  end. The holdout hit the same lag: seven currencies' rates are monthly (OECD) and end in
  October, so each asset now runs to the last date it has both a price and its rates, and the
  report lists those dates.
- The first full run's manifest showed uncommitted code (the report module was being written at
  the same time). The study was re-run from a clean commit, and the manifest now lists any
  uncommitted files instead of a yes/no flag.

## Limitations
- Fixed costs per asset class, swept from 0x to 3x, not measured spreads.
- No borrow spread on negative cash.
- Every series has one value a day, so only close-based rules run; FX fixes at noon New York,
  Treasury yields at about 3:30 pm.
- The bond indices are not traded bonds (no roll-down, no bid-ask). The 2 bp cost for them is
  the ETF rate carried over, not a measured spread.
- The effective number of trials (participation ratio) is generous to the best trial; the DSR
  with the raw trial count is reported alongside.
- The currency results are a replication: their earlier development results and holdout had
  been seen before the rerun.

## Next steps
- Pillar 6 and 7 strategies run through the same engines, trial log and tests.
- A no-trade band, a borrow spread and measured spreads, each added to both engines.
