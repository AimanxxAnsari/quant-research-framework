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
| 10.2 | Allocation instability by simulation (DeMiguel et al. pattern), README section ([ADR-0052](../decisions/ADR-0052-allocation-simulation-design.md)) | this PR (stacked on #39) |
| 10.3 | Nelson-Siegel-Svensson, GSW known answer, curve PCA, Vasicek and CIR | planned |
| 10.4 | Curve and FX factors on simulated data | planned |
| 10.5 | Pre-registration of the real-data comparison | planned |
| 10.6 | Real-data walk-forward study | planned |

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
