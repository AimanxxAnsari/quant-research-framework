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
| hedge ratios and rules | Rolling OLS vs Kalman hedge ratio; OU fit, half-life, s-score rules | 6.4 (planned) |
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

## Edge cases
- A half-life of infinity means no mean reversion ($\phi = 1$), which is how a break is written.
- Sector sizes differ by at most one; each stock loads on the market and its own sector only.
