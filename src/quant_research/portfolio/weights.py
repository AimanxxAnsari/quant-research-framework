"""Portfolio weights from a covariance matrix (and expected returns where needed).

Every rule returns fully invested weights (they sum to one). The quadratic rules solve

    minimise   1/2 w' Sigma w - c' w     subject to   1' w = 1   (and w >= 0 if long only)

with c = 0 for minimum variance and c = mu / gamma for mean-variance with risk aversion gamma
(maximise mu' w - gamma / 2 w' Sigma w). Without the sign constraint the answer is closed form:

    w = Sigma^-1 (c + lambda 1),    lambda = (1 - 1' Sigma^-1 c) / (1' Sigma^-1 1).

Long only, SLSQP finds the support (the assets held), the closed form is then solved exactly
on that support, and the KKT conditions are checked; a solution that fails them raises
``OptimisationError`` instead of being returned.

Equal risk contribution (Maillard, Roncalli and Teiletche 2010) uses the convex form of Spinu
(2013): minimise 1/2 y' Sigma y - sum b_i ln y_i over y > 0, then w = y / sum(y). Its first
order condition y_i (Sigma y)_i = b_i makes the risk contributions proportional to the budgets
b. It is solved by cyclical coordinate descent, each step a closed-form quadratic root
(Griveau-Billion, Richard and Roncalli 2013).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.optimize import Bounds, LinearConstraint, minimize

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.portfolio.covariance import check_covariance, solve
from quant_research.portfolio.errors import OptimisationError, SingularCovarianceError
from quant_research.portfolio.risk import risk_shares

FloatArray = npt.NDArray[np.float64]

KKT_TOL = 1e-8  # on gradients, relative to the largest variance
SUPPORT_TOL = 1e-9  # SLSQP weights below this are treated as zero
ERC_TOL = 1e-10
ERC_MAX_ITER = 10_000


def equal_weight(n: int) -> FloatArray:
    """1/N on each of ``n`` assets."""
    if n < 1:
        raise InvalidParameterError("need at least one asset")
    return np.full(n, 1.0 / n)


def _variances(cov: npt.ArrayLike) -> FloatArray:
    m = check_covariance(cov)
    var = np.diag(m).copy()
    if float(var.min()) <= 0.0:
        raise SingularCovarianceError("every asset needs a positive variance")
    return var


def inverse_vol(cov: npt.ArrayLike) -> FloatArray:
    """Weights proportional to 1 / sigma_i (correlations ignored)."""
    inv = 1.0 / np.sqrt(_variances(cov))
    out: FloatArray = inv / inv.sum()
    return out


def inverse_variance(cov: npt.ArrayLike) -> FloatArray:
    """Weights proportional to 1 / sigma_i^2 (the minimum-variance answer if uncorrelated)."""
    inv = 1.0 / _variances(cov)
    out: FloatArray = inv / inv.sum()
    return out


def _linear(c: npt.ArrayLike | None, n: int) -> FloatArray:
    if c is None:
        return np.zeros(n)
    v = np.asarray(c, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise MisalignedDataError(f"expected returns must be {n} finite values")
    return v


def _budget_qp_closed_form(m: FloatArray, c: FloatArray) -> FloatArray:
    s_inv_1 = solve(m, np.ones(len(c)))
    s_inv_c = solve(m, c)
    lam = (1.0 - float(s_inv_c.sum())) / float(s_inv_1.sum())
    out: FloatArray = s_inv_c + lam * s_inv_1
    return out


def _check_kkt(m: FloatArray, c: FloatArray, w: FloatArray) -> None:
    held = w > 0.0
    grad = m @ w - c
    lam = float(grad[held].mean())
    tol = KKT_TOL * float(np.abs(np.diag(m)).max())
    if float(np.abs(grad[held] - lam).max()) > tol or bool((grad[~held] < lam - tol).any()):
        raise OptimisationError("long-only solution fails the KKT conditions")


def _long_only_qp(m: FloatArray, c: FloatArray) -> FloatArray:
    n = len(c)

    def objective(w: FloatArray) -> float:
        return 0.5 * float(w @ m @ w) - float(c @ w)

    def gradient(w: FloatArray) -> FloatArray:
        out: FloatArray = m @ w - c
        return out

    res = minimize(
        objective,
        np.full(n, 1.0 / n),
        jac=gradient,
        method="SLSQP",
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(np.ones((1, n)), 1.0, 1.0),
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    if not res.success:
        raise OptimisationError(f"SLSQP did not converge: {res.message}")
    support = np.asarray(res.x) > SUPPORT_TOL
    w = np.zeros(n)
    w[support] = _budget_qp_closed_form(m[np.ix_(support, support)], c[support])
    if bool((w < 0.0).any()):
        raise OptimisationError("exact solve on the SLSQP support gave a negative weight")
    _check_kkt(m, c, w)
    return w


def min_variance(cov: npt.ArrayLike, long_only: bool = True) -> FloatArray:
    """Global minimum-variance weights; closed form Sigma^-1 1 / 1' Sigma^-1 1 if shorts are
    allowed."""
    m = check_covariance(cov)
    c = np.zeros(m.shape[0])
    return _long_only_qp(m, c) if long_only else _budget_qp_closed_form(m, c)


def mean_variance(
    mean: npt.ArrayLike, cov: npt.ArrayLike, risk_aversion: float, long_only: bool = True
) -> FloatArray:
    """Fully invested mean-variance weights maximising mu' w - gamma / 2 w' Sigma w. ``mean``
    and ``cov`` are in the same units per period."""
    if not risk_aversion > 0.0:
        raise InvalidParameterError(f"risk_aversion must be positive, got {risk_aversion}")
    m = check_covariance(cov)
    c = _linear(mean, m.shape[0]) / risk_aversion
    return _long_only_qp(m, c) if long_only else _budget_qp_closed_form(m, c)


def _budgets(budget: npt.ArrayLike | None, n: int) -> FloatArray:
    if budget is None:
        return np.full(n, 1.0 / n)
    b = np.asarray(budget, dtype=float)
    if b.shape != (n,) or not np.isfinite(b).all() or float(b.min()) <= 0.0:
        raise InvalidParameterError(f"risk budgets must be {n} positive values")
    out: FloatArray = b / b.sum()
    return out


def equal_risk_contribution(
    cov: npt.ArrayLike, budget: npt.ArrayLike | None = None, tol: float = ERC_TOL
) -> FloatArray:
    """Long-only weights whose risk contributions are proportional to ``budget`` (equal if
    None). Raises ``OptimisationError`` if the contributions miss the budgets by more than
    1e-6 after convergence."""
    var = _variances(cov)
    m = check_covariance(cov)
    b = _budgets(budget, len(var))
    y = b / np.sqrt(var)  # inverse-vol start: exact when correlations are equal
    for _ in range(ERC_MAX_ITER):
        y_old = y.copy()
        for i in range(len(y)):
            other = float(m[i] @ y) - var[i] * y[i]
            y[i] = (-other + np.sqrt(other * other + 4.0 * var[i] * b[i])) / (2.0 * var[i])
        if float(np.abs(y - y_old).max()) <= tol * float(y.max()):
            break
    else:
        raise OptimisationError(f"risk parity did not converge in {ERC_MAX_ITER} sweeps")
    w: FloatArray = y / y.sum()
    if float(np.abs(risk_shares(w, m) - b).max()) > 1e-6:
        raise OptimisationError("risk parity converged but contributions miss the budgets")
    return w
