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
| PCA and copulas | PCA residual stat arb on the curve and the panel; copula signals | 6.5 (planned) |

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

## Edge cases
- A half-life of infinity means no mean reversion ($\phi = 1$), which is how a break is written.
- Sector sizes differ by at most one; each stock loads on the market and its own sector only.
