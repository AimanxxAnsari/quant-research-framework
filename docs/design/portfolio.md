# Portfolio construction, curve and short-rate models, factors (Pillar 10)

Package: `src/quant_research/portfolio/`. Decisions:
[ADR-0050](../decisions/ADR-0050-pillar10-scope.md) (scope),
[ADR-0051](../decisions/ADR-0051-portfolio-conventions.md) (conventions).

## Purpose
Answer "which allocation method survives out of sample?" on the 7 Treasury par-bond indices and
9 currencies (carry included), with every method checked first on known answers and on
simulated markets where the true optimum is known.

## Steps
| Step | Content | Status |
|---|---|---|
| 10.1 | Covariance estimators, allocators, risk contributions, known-answer tests | PR #39 |
| 10.2 | Allocation instability by simulation (DeMiguel et al. pattern), README section ([ADR-0052](../decisions/ADR-0052-allocation-simulation-design.md)) | PR #46 |
| 10.3 | Nelson-Siegel-Svensson, GSW known answer, curve PCA, Vasicek and CIR ([ADR-0053](../decisions/ADR-0053-curve-and-short-rate-models.md)) | PR #49 |
| 10.4 | Curve and FX factors on simulated data ([ADR-0054](../decisions/ADR-0054-factor-definitions.md)) | PR #51 |
| 10.5 | Pre-registration of the real-data comparison ([PREREGISTRATION.md](../projects/pillar-10/PREREGISTRATION.md)), approved by the owner 2026-12-25 | PR #52 |
| 10.6 | Real-data walk-forward study (`qrf study pillar10-real`), holdout frozen ([PROJECT.md](../projects/pillar-10/PROJECT.md)) | this PR |

## Units
Simple returns per period (monthly in the studies). Means and covariances are per period and
annualised only in reports (ADR-0051).

## Modules
| Module | Contents |
|---|---|
| `errors.py` | `NotPositiveSemidefiniteError`, `SingularCovarianceError`, `OptimisationError`, `EstimationError` |
| `covariance.py` | `check_covariance` (PSD), `cholesky`, `solve`, `sample_cov`, `ml_cov`, `ewma_cov`, `ledoit_wolf`, `oas` |
| `means.py` | `sample_mean`, `bayes_stein_mean` (Jorion 1986) |
| `risk.py` | `portfolio_vol`, `risk_contributions`, `risk_shares` |
| `weights.py` | `equal_weight`, `inverse_vol`, `inverse_variance`, `min_variance`, `mean_variance`, `equal_risk_contribution`, `max_sharpe` (reference only) |
| `hrp.py` | `correlation_distance`, `quasi_diagonal_order`, `hrp_weights` |
| `simulate.py` | `MarketSpec`, `stylised_market` (bonds and currencies), `OneFactorSpec`, `one_factor_market`, `simulate_returns`, `true_sharpe`, `certainty_equivalent`, `turnover` |
| `curves.py` | `CurveParams`, `loadings`, `zero_yields`, `discount`, `par_yields`, `fit_fixed`, `fit_nelson_siegel`, `fit_svensson`, `fit_svensson_par` |
| `curve_pca.py` | `fit_curve_pca` (from `pairs.pca`), `pca_scores` |
| `shortrate.py` | `ShortRateParams`, `feller`, Vasicek and CIR `*_simulate`, `*_fit`, `*_bond_price`, `cir_loglik`, `mc_bond_price` |
| `factors.py` | `empirical_curve_factors`, `nelson_siegel_factors`, `currency_excess_returns`, `fx_factors` (dollar, carry), `factor_exposures`, `factor_covariance` |
| `allocators.py` | `Allocator` protocol, one dataclass per method (estimator plus rule), `standard_methods` |

## Estimators
Ledoit-Wolf shrinks the ML covariance $S$ towards $\mu I$, $\mu = \operatorname{tr}(S)/p$:

$$\hat\Sigma = (1-\delta) S + \delta \mu I, \qquad \delta = \frac{\min(b^2, d^2)}{d^2},\quad d^2 = \tfrac{1}{p}\lVert S - \mu I\rVert_F^2,\quad b^2 = \tfrac{1}{p n^2}\sum_t \lVert x_t x_t' - S\rVert_F^2.$$

OAS uses the same target with $\delta = \min\big(\frac{a + \mu^2}{(n+1)(a - \mu^2/p)}, 1\big)$,
$a = \operatorname{mean}(S^2)$, as scikit-learn computes it.

Bayes-Stein means shrink towards the mean of the sample minimum-variance portfolio:

$$\hat\mu_{BS} = (1-\phi)\hat\mu + \phi \mu_0 \mathbf{1}, \qquad \phi = \frac{N+2}{(N+2) + T(\hat\mu - \mu_0\mathbf{1})' S^{-1}(\hat\mu - \mu_0\mathbf{1})}.$$

## Rules
Minimum variance and mean-variance solve
$\min_w \tfrac12 w'\Sigma w - c'w$ subject to $\mathbf{1}'w = 1$ (and $w \ge 0$ long only), with
$c = 0$ or $c = \mu/\gamma$. Unconstrained:

$$w = \Sigma^{-1}(c + \lambda \mathbf{1}), \qquad \lambda = \frac{1 - \mathbf{1}'\Sigma^{-1}c}{\mathbf{1}'\Sigma^{-1}\mathbf{1}}.$$

Risk contributions $RC_i = w_i(\Sigma w)_i/\sigma_p$ sum to $\sigma_p$. Equal risk contribution
minimises $\tfrac12 y'\Sigma y - \sum_i b_i \ln y_i$, whose optimum has
$y_i(\Sigma y)_i = b_i$; $w = y/\sum y$. HRP follows Lopez de Prado (2016): cluster, order the
leaves, bisect the ordered list and split each parent's weight by inverse cluster variance.

## Known answers (tested)
| Check | Expected |
|---|---|
| Ledoit-Wolf and OAS, five shapes incl. fewer periods than assets | equal `sklearn.covariance.ledoit_wolf` / `oas`: intensity to 1e-12, matrix to 1e-10 |
| Sample covariance from 10 periods of 16 assets | Cholesky raises `SingularCovarianceError`; both shrunk versions invert |
| EWMA | equals the weighted sum written out by hand |
| Non-symmetric, indefinite, non-square or NaN matrix | `NotPositiveSemidefiniteError` |
| Two-asset minimum variance | $w_1 = (\sigma_2^2 - \rho\sigma_1\sigma_2)/(\sigma_1^2 + \sigma_2^2 - 2\rho\sigma_1\sigma_2)$ to 1e-14 |
| General minimum variance, shorts allowed | $\Sigma^{-1}\mathbf{1}/\mathbf{1}'\Sigma^{-1}\mathbf{1}$ |
| Long-only minimum variance | no lower variance among 2,000 random long-only portfolios; the corner case $[1, 0]$ exact |
| Mean-variance | closed form; tends to minimum variance as $\gamma \to \infty$ and with equal means |
| Risk contributions | sum to $\sigma_p$ to 1e-12 |
| ERC with equal correlations | equals inverse vol; contributions equal to 1e-9; arbitrary budgets met |
| HRP on a diagonal covariance | equals inverse-variance weights to 1e-14 |
| HRP on two uncorrelated blocks | the leaf order keeps each block together |
| HRP on random covariances | equals Lopez de Prado's appendix code to 1e-14 |
| Bayes-Stein | phi in (0, 1); equal sample means give phi = 1 |
| Long-only active set | from any starting support (all assets, or one) reaches the solver's answer to 1e-12 |
| Max Sharpe | unconstrained equals $\sqrt{\mu'\Sigma^{-1}\mu}$; long-only beats 5,000 random long-only portfolios |
| Stylised markets | vols, Sharpe ratios and correlations equal the spec; 400,000 simulated months recover the mean and covariance |

## Simulation study (step 10.2)
`studies/pillar10_sim.py` and `studies/pillar10.py`; design in ADR-0052. Estimated weights are
valued with the true parameters, against the true long-only maximum Sharpe portfolio and 1/N.
Results are in the README section and `reports/pillar10/`.

## Curves and short rates (step 10.3)
Conventions follow GSW (ADR-0053). The Svensson zero curve, with $g(x) = (1-e^{-x})/x$:

$$y(n) = \beta_0 + \beta_1 g(n/\tau_1) + \beta_2\big[g(n/\tau_1) - e^{-n/\tau_1}\big] + \beta_3\big[g(n/\tau_2) - e^{-n/\tau_2}\big].$$

Par yield with semiannual coupons and discount factors $d(t) = e^{-y(t)t/100}$:
$c(n) = 200\,(1 - d(n)) / \sum_{k=1}^{2n} d(k/2)$.

Vasicek $dr = \kappa(\theta - r)dt + \sigma dW$ has the exact transition
$r_{t+\Delta} = \theta + (r_t - \theta)e^{-\kappa\Delta} + \varepsilon$,
$\operatorname{Var}\varepsilon = \sigma^2(1 - e^{-2\kappa\Delta})/(2\kappa)$, so its MLE is OLS.
CIR $dr = \kappa(\theta - r)dt + \sigma\sqrt{r}\,dW$ has
$2cr_{t+\Delta} \sim \chi'^2\big(4\kappa\theta/\sigma^2,\ 2cr_te^{-\kappa\Delta}\big)$,
$c = 2\kappa/(\sigma^2(1 - e^{-\kappa\Delta}))$.

| Check | Expected |
|---|---|
| GSW parameters on 2008-12-31, 2015-06-30, 2023-06-30 | rebuild the published zero yields (7 maturities) and par yields (5) to 5e-4 |
| Flat curve | zero yields flat; par yield $2(e^{0.025} - 1)$ for a flat 5% |
| Limits | $y(0) = \beta_0 + \beta_1$, $y(\infty) = \beta_0$ |
| Fixed-decay OLS, Nelson-Siegel, Svensson on exact curves | betas exact; tau recovered to 1e-5; Svensson betas to 1e-3 when identified |
| Svensson with 1bp noise | fitted curve within 2bp of the truth at every tenor |
| Svensson to par yields | zero curve recovered to 1e-3; fitting par quotes as zeros misses by more |
| Curve PCA on simulated Nelson-Siegel curves | top three explain over 95%; first loading all positive; second tilts; first score tracks the level factor (corr > 0.9) |
| Vasicek | stationary mean and sd; MLE recovers sigma to 1%, kappa within 3 asymptotic sd; refuses an explosive series |
| CIR | positive paths; stationary mean and variance; MLE recovers sigma to 2%; log likelihood finite at large noncentrality |
| Bond prices | closed forms equal Monte Carlo within 4 standard errors plus trapezoid bias; $P(0) = 1$; Vasicek long yield $\theta - \sigma^2/(2\kappa^2)$ |

## Factors (step 10.4)
Definitions in ADR-0054. Curve: level $(y_{0.25} + y_2 + y_{10})/3$, slope $y_{10} - y_{0.25}$,
curvature $2y_2 - y_{0.25} - y_{10}$; also daily Nelson-Siegel betas and PCA scores. FX, with
$rx_{i,t+1} = \Delta q_{i,t+1} - fp_{i,t}$:

$$\text{DOL}_{t+1} = \frac{1}{N_t}\sum_i rx_{i,t+1}, \qquad \text{CAR}_{t+1} = \frac{1}{3}\sum_{i \in \text{top 3}} rx_{i,t+1} - \frac{1}{3}\sum_{i \in \text{bottom 3}} rx_{i,t+1}.$$

| Check | Expected |
|---|---|
| Flat curves | level equals the yield; slope and curvature zero |
| Nelson-Siegel factors on noise-free simulated curves | equal the simulated factors to 1e-9; with noise, level corr > 0.99 |
| Carry market, no shocks, b = 0 | carry = top-minus-bottom differential x tau / 100 and dollar = mean differential x tau / 100, exactly |
| Pure dollar shock under parity | carry factor exactly zero; dollar factor carries the shock |
| No look-ahead | factors on a series cut at t equal the full-series factors up to t; a held currency with no return raises |
| Carry premium | mean within 3 standard errors of zero when b = 1; above 3 when b = 0 |
| Exposures | known betas, alpha and residual variance recovered on 5,000 simulated periods |
| Factor covariance | equals $B\Sigma_fB' + D$; a non-PSD factor covariance raises |
