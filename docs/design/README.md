# Design index

Design docs describe how each component works. Decision records (in
[`../decisions/`](../decisions/)) record why, including the options that were rejected.

## Design docs

| Component | Doc | Pillar |
|---|---|---|
| Collectors, raw store, clean tables, quality checks | [data-foundation.md](data-foundation.md) | 0 |
| Returns, volatility, distributions, dependence, random-walk tests | [stats-toolkit.md](stats-toolkit.md) | 2 |
| Synthetic generators and known-answer tests; tools for judging many backtests | [validation.md](validation.md) | 5, 4 |
| Backtester: two engines, look-ahead check, comparison | [backtester.md](backtester.md) | 4 |
| Streamlit app: engine lab with the engine toggle, study explorer | [app.md](app.md) | 4 |
| Pairs and stat arb: simulated markets, pair tests, hedge ratios, PCA, copulas | [pairs.md](pairs.md) | 6 |
| Carry, the forward-premium regression, momentum and trend portfolios | [trend-carry.md](trend-carry.md) | 7 |
| Volatility models, forecast evaluation against a noisy proxy, volatility targeting | [volatility.md](volatility.md) | 11 |

## Key decisions and trade-offs

| ADR | Decision | Main trade-off or rejected alternative |
|---|---|---|
| [0001](../decisions/ADR-0001-tooling-and-layout.md) | uv, src layout, DuckDB + Parquet, plain Python | dbt and Airflow deferred: more moving parts than one person needs now |
| [0002](../decisions/ADR-0002-data-licensing.md) | Never commit data; publish derived results only | Results reproduce with the reader's own free keys rather than from frozen data |
| [0003](../decisions/ADR-0003-immutable-raw-store.md) | Immutable, hashed raw snapshots with a manifest | More disk than overwriting, in exchange for lineage and revision history |
| [0004](../decisions/ADR-0004-quality-checks.md) | Own PASS / WARN / FAIL checks, non-zero exit on FAIL | Pandera and dbt tests rejected for now; ranges are sanity bounds, not opinions |
| [0005](../decisions/ADR-0005-statistics-conventions.md) | Log returns, adjusted prices, 252 days, robust tests, Holm correction | Simple returns and homoskedastic tests rejected for statistics |
| [0006](../decisions/ADR-0006-validate-on-synthetic-data-first.md) | Every method is checked on synthetic data with a known answer | Validating on real data alone cannot tell skill from estimator bias |
| [0007](../decisions/ADR-0007-engineering-standards.md) | Error family, strict typing on core maths, pre-commit, 3.12/3.13 CI | Strict typing everywhere rejected: pandas stubs make study scripts noisy |
| [0008](../decisions/ADR-0008-short-rates-for-fx-carry.md) | Daily overnight rates for USD, EUR, GBP; monthly OECD rates for the other seven currencies | ECB policy-rate proxy for EUR rejected once EONIA was found on FRED; monthly carry is approximate |
| [0009](../decisions/ADR-0009-backtest-conventions.md) | Target weights; fill at next open or next close; fixed bps costs; interest on cash and FX balances; adjusted ETF prices | Same-close fills rejected as look-ahead; spread estimators rejected for fixed, swept costs |
| [0010](../decisions/ADR-0010-two-backtest-engines.md) | A fast weights engine and a bar-by-bar loop engine that must agree, plus a look-ahead check and a vectorbt cross-check | One shared accounting core rejected: a bug in it would pass the comparison |
| [0011](../decisions/ADR-0011-overfitting-toolkit.md) | DSR with an effective trial count, PBO by CSCV, purged k-fold and CPCV, haircut Sharpe, SPA / StepM, full metrics and cost sweep | ONC clustering deferred; Harvey-Liu correlated adjustment not reproducible, Holm and BHY on logged trials instead |
| [0012](../decisions/ADR-0012-popular-rules-study-design.md) | Popular-rules study: 14 families, 2,364 trials, buy-and-hold / cash benchmarks, pre-registered with a sealed holdout | Cash as the ETF benchmark rejected (rewards the equity premium); intraday rules dropped |
| [0013](../decisions/ADR-0013-engine-lab-app.md) | Local Streamlit app with a synthetic demo market: engine lab (weights, loop or both) and a read-only study explorer | Public hosting rejected (vendor prices); an in-app validation page rejected (invites fishing) |
| [0014](../decisions/ADR-0014-data-terms.md) | Follow each source's current terms: Tiingo switched off, Pillar 2 and 4 results withdrawn, FRED third-party series local only, attributions in the README | Paid Tiingo licence rejected (cost); publishing aggregated statistics on the free plan rejected (no persistence allowed) |
| [0015](../decisions/ADR-0015-public-data-only.md) | Public data only: Tiingo collector and copyrighted FRED series (VIX, OVX, GVZ, ECB deposit rate) removed; pluggable price sources, none today | Keeping Tiingo switched off rejected |
| [0016](../decisions/ADR-0016-attribution-and-eur-rate.md) | Credit every publisher; OECD euro area rate instead of EONIA; SOFR and the French collector dropped | Keeping EONIA and SOFR with notices rejected |
| [0017](../decisions/ADR-0017-public-price-series.md) | Daily price series from public data: par-bond total-return indices from constant-maturity yields, Brent spot; one value a day | WTI rejected (negative spot); duration-convexity approximation rejected (exact repricing is as cheap) |
| [0018](../decisions/ADR-0018-pillar2-on-public-data.md) | Pillar 2 rebuilt on public data: bond indices, Brent, six currencies; range estimators on synthetic bars with a known volatility | Dropping the estimator comparison rejected; equities not available on public terms |
| [0019](../decisions/ADR-0019-pillar4-public-rerun.md) | Pillar 4 rerun on public data: 546 close-only trials (507 after Brent was removed, ADR-0020), holdout A with the verdict on unseen assets, frozen forward holdout B from 2027-12-01 | Forward-only holdout and dropping currencies rejected |
| [0020](../decisions/ADR-0020-no-eia-oil-prices.md) | No EIA oil prices: spot is vendor data (Refinitiv), futures are exchange data; Brent removed from Pillars 2 and 4 | Keeping them with credit, or a monthly survey price, rejected |
| [0021](../decisions/ADR-0021-futures-lab-on-simulated-market.md) | Futures lab on a simulated Schwartz-Smith market, with CFTC positioning and EIA inventories as the real data | EIA futures archive (exchange data), one-factor model, skipping the pillar |
| [0022](../decisions/ADR-0022-roll-and-back-adjustment.md) | Roll N business days before the last trading day; Panama, ratio and return index built together and reconciled | Volume or open-interest rolls (need exchange data) |
| [0023](../decisions/ADR-0023-schwartz-smith-kalman-fit.md) | Schwartz-Smith by Kalman filter and maximum likelihood: weekly, five curve positions, Hessian standard errors | Daily data; bootstrap standard errors |
| [0024](../decisions/ADR-0024-cftc-and-eia-collectors.md) | CFTC (public API) and EIA (keyless survey spreadsheets) collectors; publication-dated access; open-interest identity check | Yearly CFTC zips; EIA API (needs a registered key) |
| [0025](../decisions/ADR-0025-pillar6-on-public-data.md) | Pillar 6 on public data: Treasury curve butterflies, FX pairs, a simulated stock panel; 3, 7 and 20-year indices added; pre-registered, judged with the Pillar 4 toolkit | Real stock pairs rejected (no reusable public prices); dropping copulas rejected (user choice, trial count capped instead) |
| [0026](../decisions/ADR-0026-johansen-restricted-constant.md) | Own Johansen trace test, constant restricted to the cointegrating relation (Osterwald-Lenum Table 1*) | statsmodels' default (unrestricted constant) rejected: 12% false positives on driftless walks at a nominal 5% |
| [0030](../decisions/ADR-0030-pillar7-design.md) | Pillar 7: FX carry, bond carry and roll-down, the Fama regression and momentum; monthly at month ends with OECD rates lagged a month; terciles headline; one pre-registered spec per study and a forward holdout | Daily rebalancing rejected (monthly rates, more cost); a development and holdout split rejected (no unseen past period for the currencies) |
| [0060](../decisions/ADR-0060-pillar11-scope-on-public-data.md) | Pillar 11: volatility targeting in place of the variance risk premium; HAR on daily squared returns | VRP rejected (implied volatility is not public); VRP on simulated data only rejected (no real result) |
| [0061](../decisions/ADR-0061-volatility-forecast-conventions.md) | Forecast = expected sum of squared daily returns over h days; zero mean; fit on percent returns; refit every 21 days; EGARCH by fixed antithetic simulation | Annualised vol rejected (hides the horizon); daily refits rejected (cost); arch's simulation rejected (rows change with the sample cut) |
| [0090](../decisions/ADR-0090-multi-session-workflow.md) | One coordinator and parallel worker sessions in worktrees; studies and series registered per pillar, ADR blocks per pillar | Workers merging their own PRs rejected (shared files drift); one sequential session rejected (slow) |
