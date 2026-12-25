# ADR-0051: Portfolio construction conventions

- **Date:** 2026-12-25
- **Status:** accepted

## Context
Small choices (return type, covariance divisor, which shrinkage formula, how a constrained
optimiser is trusted) change allocation results. They are fixed once here for Pillar 10.

## Decisions
| Topic | Choice | Rejected alternative and why |
|---|---|---|
| Return type | Simple returns per period for every allocation input and output. This is the exception ADR-0005 already allows for portfolio aggregation | Log returns: a portfolio's log return is not the weighted sum of its assets' log returns |
| Units | Means and covariances per period (monthly in the study); annualised only in reports, by 12 and sqrt(12) | Annualising inside the estimators: hides the horizon |
| Sample covariance | Divisor n - 1 | Divisor n: biased, kept only as the input to shrinkage |
| Shrinkage input | Demeaned covariance with divisor n, as scikit-learn uses, so our shrinkage equals scikit-learn's to 1e-10 | n - 1: would make the reference test approximate |
| Ledoit-Wolf | Ledoit and Wolf (2004, JMA) identity target, mu I with mu = trace / p | Constant-correlation target ("Honey, I shrunk"): a different estimator; could be added later as its own trial |
| OAS | scikit-learn's form, which drops a 2 / p factor in both the numerator and denominator of Chen et al. (2010) Eq. 23 | The paper's exact formula: no maintained reference to test against; the difference shrinks as p grows |
| EWMA covariance | RiskMetrics, lambda 0.94, zero mean, weights normalised to sum to one (ADR-0005, ADR-0061) | Demeaned EWMA: adds estimation error for tiny monthly means |
| PSD check | Symmetric to 1e-10 relative; smallest eigenvalue at least -1e-10 times the largest; the matrix is then exactly symmetrised. Anything that is inverted must pass a Cholesky factorisation | Silent clipping of negative eigenvalues: hides a bad input |
| Inverses | Never formed; Sigma^-1 b by two triangular solves on the Cholesky factor | `np.linalg.inv`: less stable and hides singularity |
| Long-only quadratic problems | SLSQP finds the support; the closed form is then solved exactly on that support and the KKT conditions are checked to 1e-8 of the largest variance; failure raises `OptimisationError` | Trusting SLSQP output: tolerances of about 1e-6 break exact known-answer tests and can return a quietly wrong corner |
| Mean-variance | Maximise mu' w - gamma / 2 w' Sigma w with 1' w = 1; gamma = 5 by default | Maximum Sharpe ratio: undefined when every estimated mean is negative |
| ERC | Spinu (2013) convex form solved by cyclical coordinate descent, started from inverse vol; contributions checked against the budgets to 1e-6 | Newton on the nonconvex form: can stall; SLSQP on squared differences: slow and loose |
| HRP | Lopez de Prado (2016) exactly as in his code: single linkage on the Euclidean distance between columns of the correlation-distance matrix, leaf order, bisection of the ordered list in halves | Bisecting at the dendrogram's own splits: a later variant, not the paper's method |

## Consequences
- Every estimator and rule has a known-answer test (`tests/test_portfolio_*.py`).
- Changing any of these needs a new ADR.
