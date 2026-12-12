# Pairs and statistical arbitrage (Pillar 6)

Package: `src/quant_research/pairs/`. Decisions: [ADR-0025](../decisions/ADR-0025-pillar6-on-public-data.md).

## Purpose
Test whether pairs and stat-arb methods find real, tradeable mean reversion on public data
(Treasury curve, FX), after correcting for how many pairs and rules were tried. Every method is
first checked on simulated markets where the answer is known.

## Modules
| Module | Role | Step |
|---|---|---|
| `simulate.py` | Cointegrated pair with a known break and optional drifting hedge ratio; market-plus-sector factor panel with OU residuals | 6.2 |
| `screen.py` | Distance method (SSD), Engle-Granger (one ordering, MacKinnon p-values), Johansen trace test with a restricted constant | 6.3 |
| `hedge.py`, `ou.py`, `rules.py` | Rolling OLS and Kalman hedge ratios (noise by MLE); OU fit with Kendall correction and rolling s-score; s-score entry and exit rule | 6.4 |
| `pca.py` | Correlation PCA eigenportfolios and s-scores (Avellaneda and Lee); curve PCA on yield changes, residual curve, PC1/PC2-neutral butterfly weights | 6.5a |
| `copula.py` | Five copula families (density, h-function, tau, sampler), pseudo-MLE fit with AIC choice, ECDF marginals, Liew-Wu conditional-probability rule | 6.5b |
| `rules.py` (distance, stop), `curve.py`, `sharpe_diff.py`, `halfyear.py` | Distance rule and stop-loss layer; par-bond duration, butterfly bond weights and Treasury costs; Ledoit-Wolf Sharpe-difference test; each trial's signals for one asset and one half-year | 6.7 |

## Simulated markets (`simulate.py`)

Pair, one step per trading day, log prices:

$$x_t = x_{t-1} + \sigma_x e_t,\qquad \beta_t = \beta_{t-1} + \sigma_\beta u_t,\qquad
s_t = \phi\, s_{t-1} + \sigma_s v_t,\qquad y_t = \alpha + \beta_t x_t + s_t$$

with $\phi = 0.5^{1/h}$ for half-life $h$, and $\phi = 1$ from `break_at` on (the pair stops being
cointegrated on a known day). The spread starts in its stationary distribution.

Panel (in the spirit of Avellaneda and Lee 2010): stock $i$ in sector $g(i)$ has

$$r_{it} = b_i f^{mkt}_t + c_i f^{g(i)}_t + (X_{it} - X_{i,t-1}),\qquad X_{it} = \phi_i X_{i,t-1} + \sigma_\epsilon w_{it}$$

Loadings and half-lives are drawn uniformly; a set share of stocks has $\phi_i = 1$, the known
negatives for any mean-reversion screen.

Invariants (tested):
- $y_t - \alpha - \beta_t x_t = s_t$ exactly; panel log prices minus the cumulative factor part
  equal $X_t - X_0$ exactly.
- Same seed, same output.
- Every bad input (non-positive volatility or half-life, a break outside the sample, fewer than
  two stocks per sector, a random-walk share of 1) raises `InvalidParameterError`.

Known answers (tested, fixed seeds):
- Engle-Granger finds the constant pair cointegrated and its hedge ratio within 0.02.
- AR(1) recovers the spread half-life within one day (9.3 for a true 10 over 20,000 days).
  The gap is sampling noise: the standard error is about 0.4 days, while the small-sample OLS
  bias (`stats/mean_reversion.py`) is about 0.03 days at this length. It matters on short
  windows, which is where step 6.4 has to deal with it.
- Across 40 seeds ADF rejects a unit root before the break 100% of the time and after it 7.5%
  (nominal 5%).
- The top five principal components span the true loadings (smallest canonical correlation
  0.97).
- Residual half-lives come back with a median error of 6%; random-walk residuals fit a
  half-life above 300 days.

## Pair tests (`screen.py`)

- **Distance:** each log price minus its first value; pairs ranked by the sum of squared
  differences. No test, implicit hedge ratio of one.
- **Engle-Granger:** y on x with a constant, ADF on the residual with one fixed lag, MacKinnon
  p-values. One ordering only: keeping the better of two orderings raised false positives from
  5.0% to 8.5% at 1,000 days. The ordering is fixed by the pre-registration, not the data.
- **Johansen:** own reduced-rank regression (ADR-0026). Restricted constant by default:
  6.5% false positives at 1,000 days against 12.0% for statsmodels' unrestricted default.
  Rank decision at 90, 95 or 99 percent, up to four series.

Inputs are checked at the boundary: fewer than 30 observations, NaN or infinite values,
unequal lengths, constant series, duplicate column names, an unknown constant case or level.

Findings from `qrf study pillar6` (fixed seeds, all in the README):
- Engle-Granger is more powerful than Johansen for a single pair in these simulations (for a
  20-day half-life at 1,000 days: 98% against 82%).
- Slow pairs need long samples: a 40-day half-life is found 53% of the time at 1,000 days and
  9% at 250.
- In a 1,225-pair screen with 10 true pairs, at 500 days the distance method's top 10 holds
  more true pairs than Engle-Granger's (4.0 against 2.5); at 2,000 days Engle-Granger wins
  (8.8 against 4.6). Holm keeps 6.0 true pairs at 2,000 days and 0.4 at 500, with about 0.1
  false pairs either way. The study must use long formation windows or accept low power.

## Hedge ratios, OU fit and rules (`hedge.py`, `ou.py`, `rules.py`)

- **No look-ahead:** every hedge estimate reported on day $t$ uses data up to $t-1$; the
  s-score on day $t$ uses data up to $t$, and the position it triggers applies from $t+1$.
  Tests truncate the data and check earlier values do not change.
- **Kalman:** $\theta_t = (\alpha_t, \beta_t)$ follows a random walk with step sds
  $(q_\alpha, q_\beta)$; $y_t = \alpha_t + \beta_t x_t + e_t$, $e_t \sim N(0, r^2)$. Noise
  levels by maximum likelihood (Nelder-Mead on logs). With $q = 0$ it is recursive least
  squares, tested against OLS on the first $t$ days to $10^{-6}$. On a white-noise spread
  the fit recovers $q_\beta$ = 0.0032 (true 0.003) and $r$ = 0.0041 (true 0.004).
- **OU:** AR(1) by OLS; optional Kendall correction $\hat\phi + (1 + 3\hat\phi)/n$, capped
  below one. On 120-day windows the raw median half-life is 10.5 for a true 20, corrected
  21.3. The correction overshoots on some windows (true 30, 120 days: 37.4).
- **Rule:** open at $|s| > 1.25$, close when $s$ crosses back inside $\pm 0.5$, optional stop
  with no re-entry until $|s|$ is back inside the open level; a missing score closes the
  position.

Findings (`qrf study pillar6`): the Kalman filter has the lowest hedge-ratio error in all
four settings, including an autocorrelated spread (0.030 against 0.077 for 250-day OLS with
a drifting ratio). These are estimation errors, not trading results.

## PCA stat arb (`pca.py`)

- **Stocks:** top k eigenvectors of the correlation matrix on a 252-day window; eigenportfolio
  weights $v_{ij}/\sigma_i$; OLS of each stock on the factor returns with an intercept (so
  residuals are orthogonal to the factors and sum to zero, tested); OU fit (vectorised AR(1))
  on the last 60 days of the cumulative residual; s-score $(X_t - m)/\sigma_{eq}$. No score
  when the fitted half-life exceeds `max_half_life`. Optional Kendall correction.
- **Curve:** PCA of yield changes (covariance, same units); residual $(I - WW')(y - \bar y)$,
  orthogonal to the factors (tested); butterfly weights put 1 on the belly and solve the two
  wings so PC1 and PC2 exposure is zero (tested). Weights are in yield space; converting to
  bond positions needs durations (step 6.6).
- The simulated curve (`CurveSpec`) is Nelson-Siegel level, slope and curvature as random
  walks plus OU noise per tenor; three PCs span the Nelson-Siegel loadings (tested).

Findings (`qrf study pillar6`):
- The half-life filter is weak on 60-day windows: with a 15-day limit, random-walk stocks
  still get a score on 72.7% of days against 92.7% for true mean-reverters. The Kendall
  correction widens the gap (20.1 to 26.7 points) but scores true mean-reverters on only
  59.7% of days.
- On the simulated curve the PCA residual tracks each tenor's true noise with correlations
  from 0.30 (2y) to 0.87; fitted half-lives run long where neighbours are slower. A
  single-tenor residual is a blend of nearby mispricings.
- No real-curve statistic has been computed; that waits for the pre-registration.

## Copulas (`copula.py`)

- **Inputs:** daily log returns of the two legs, turned into uniforms with ranks /(n+1) on the
  formation window; later days go through the formation window's empirical CDF, clipped to
  $[1/(n+1), n/(n+1)]$.
- **Families:** Gaussian, Student-t, Clayton, Gumbel, Frank, each with closed-form log density,
  h-function $h(u \mid v) = P(U \le u \mid V = v)$ and Kendall tau. Clayton and Gumbel are
  skipped when the sample tau is not positive. Fit by maximum pseudo-likelihood (bounded
  scalar search; Nelder-Mead on $(\operatorname{atanh} \rho, \log(\nu - 2))$ for Student-t);
  best by AIC.
- **Checks:** for every family the numerical derivative of $h$ in $u$ equals the density
  (relative 1e-4), which ties the two sets of formulas together; $h$ is a distribution function
  in $u$; samples (conditional inversion by vectorised bisection) have the implied tau; the
  Gaussian sampler agrees with a direct correlated-normal draw.
- **Rule** (Liew and Wu 2013 style): long y / short x when $h(u \mid v) < 0.05$ and
  $h(v \mid u) > 0.95$, the mirror for short; close when $h(u \mid v)$ crosses 0.5.

Finding (`qrf study pillar6`): AIC picks the true family 89% of the time with 250 days and
98% with 1,000 days (Gaussian is hardest); the median tau error is 0.029 and 0.012. On real
data AIC says which family fits best, not which is true.

## Real-data study (`studies/pillar6_real*.py`, step 6.7)
Runs exactly what `docs/projects/pillar-6/PREREGISTRATION.md` registers.

- **Shape.** For each asset (8 butterflies, 6 short-list pairs, the 36-pair screen) and each
  half-year, `pairs.halfyear` fits everything on the 756 days before it and returns positions
  for every rule, with and without the stop. Each half-year then runs through the weights
  engine on its own market slice, at cost multiples 0 to 3.
- **Why one backtest per half-year.** Treasury costs depend on duration at the formation-end
  yield, so they change every half-year. Running each half-year alone keeps the cost model
  simple (fixed per run) and makes every half-year start and end flat by construction.
- **Per-asset costs.** `CostModel.asset_bps` overrides the class cost for named assets; both
  engines pass asset names, and a test checks they agree. Rejected: a time-varying cost model
  in the engines, which would touch every Pillar 4 code path for one study.
- **Stop-loss layer.** `with_stop` sits on top of any rule's positions instead of changing
  each rule, so the twin differs from its trial only by going flat. It works in spread terms,
  so a long spread stops at z <= -stop whatever the rule.
- **Screen returns.** The equal-weighted screen arm is the average of the selected pairs'
  daily excess returns, which avoids a nine-currency market whose rates would have to cover
  every currency at once.
- **Guard.** `qrf study pillar6-real` refuses to run until the `pillar6-preregistration` tag
  exists. `tests/test_pillar6_real_pipeline.py` runs the whole pipeline on simulated markets.

## Edge cases
- A half-life of infinity means no mean reversion ($\phi = 1$), which is how a break is written.
- Sector sizes differ by at most one; each stock loads on the market and its own sector only.
