"""Portfolio weights from a covariance matrix (and expected returns where needed).

Every rule returns fully invested weights (they sum to one). The quadratic rules solve

    minimise   1/2 w' Sigma w - c' w     subject to   1' w = 1   (and w >= 0 if long only)

with c = 0 for minimum variance and c = mu / gamma for mean-variance with risk aversion gamma
(maximise mu' w - gamma / 2 w' Sigma w). Without the sign constraint the answer is closed form:

    w = Sigma^-1 (c + lambda 1),    lambda = (1 - 1' Sigma^-1 c) / (1' Sigma^-1 1).

Long only, SLSQP gives a starting support (the assets held); the closed form is then solved
exactly on that support and an active-set loop repairs it (drop a negative weight, add an
asset whose gradient breaks KKT) until the KKT conditions hold. If that cannot be reached,
``OptimisationError`` is raised instead of returning a wrong answer.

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
BoolArray = npt.NDArray[np.bool_]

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


def _kkt_violations(
    m: FloatArray, c: FloatArray, w: FloatArray, held: BoolArray
) -> tuple[float, int]:
    """Largest gap among held assets' gradients, and the excluded asset that most wants in
    (-1 if none): with lambda the common gradient of held assets, KKT needs
    grad_i = lambda where held and grad_i >= lambda elsewhere."""
    grad = m @ w - c
    lam = float(grad[held].mean())
    tol = KKT_TOL * float(np.abs(np.diag(m)).max())
    spread = float(np.abs(grad[held] - lam).max())
    gap = np.where(~held, lam - grad, -np.inf)
    worst = int(np.argmax(gap))
    return spread / tol, (worst if gap[worst] > tol else -1)


def _active_set(m: FloatArray, c: FloatArray, held: BoolArray) -> FloatArray:
    """Repair a starting support until the exact solution on it meets KKT: drop the most
    negative weight, or add the excluded asset that violates KKT most. Raises if it cycles."""
    held = held.copy()
    for _ in range(4 * len(c) + 10):
        w = np.zeros(len(c))
        w[held] = _budget_qp_closed_form(m[np.ix_(held, held)], c[held])
        if bool((w < 0.0).any()):
            held[int(np.argmin(w))] = False
            continue
        spread, enter = _kkt_violations(m, c, w, held)
        if spread > 1.0:
            raise OptimisationError("held assets do not share one gradient")
        if enter < 0:
            return w
        held[enter] = True
    raise OptimisationError("long-only active set did not settle")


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
    return _active_set(m, c, np.asarray(res.x) > SUPPORT_TOL)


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


def _tangency_on(m: FloatArray, mu: FloatArray) -> FloatArray:
    x = solve(m, mu)
    denom = float(x.sum())
    if denom <= 0.0:
        raise OptimisationError("no portfolio with a positive expected return on this support")
    out: FloatArray = x / denom
    return out


def max_sharpe(mean: npt.ArrayLike, cov: npt.ArrayLike, long_only: bool = True) -> FloatArray:
    """Fully invested weights with the highest mu' w / sqrt(w' Sigma w).

    Unconstrained: Sigma^-1 mu / 1' Sigma^-1 mu (needs 1' Sigma^-1 mu > 0). Long only, it
    solves min y' Sigma y subject to mu' y = 1, y >= 0 and rescales w = y / sum(y); SLSQP finds
    the support, the closed form is solved on it, and the KKT conditions are checked. Needs at
    least one positive mean. Used to value the true optimum in simulations, not as a method."""
    m = check_covariance(cov)
    mu = _linear(mean, m.shape[0])
    if float(mu.max()) <= 0.0:
        raise OptimisationError("max Sharpe needs at least one positive expected return")
    if not long_only:
        return _tangency_on(m, mu)
    n = len(mu)

    def objective(y: FloatArray) -> float:
        return 0.5 * float(y @ m @ y)

    def gradient(y: FloatArray) -> FloatArray:
        out: FloatArray = m @ y
        return out

    start = np.where(mu > 0, 1.0, 0.0) / float(mu[mu > 0].sum())
    res = minimize(objective, start, jac=gradient, method="SLSQP",
                   bounds=Bounds(np.zeros(n), np.full(n, np.inf)),
                   constraints=LinearConstraint(mu[None, :], 1.0, 1.0),
                   options={"ftol": 1e-18, "maxiter": 1000})  # fmt: skip
    if not res.success:
        raise OptimisationError(f"SLSQP did not converge: {res.message}")
    y = np.asarray(res.x)
    support = y > SUPPORT_TOL * float(y.max())
    w = np.zeros(n)
    w[support] = _tangency_on(m[np.ix_(support, support)], mu[support])
    if bool((w < 0.0).any()):
        raise OptimisationError("exact solve on the SLSQP support gave a negative weight")
    # KKT: (Sigma w)_i = nu mu_i where held and >= nu mu_i elsewhere
    grad = m @ w
    nu = float(w @ grad) / float(mu @ w)
    tol = KKT_TOL * float(np.abs(np.diag(m)).max())
    if float(np.abs(grad[support] - nu * mu[support]).max()) > tol or bool(
        (grad[~support] < nu * mu[~support] - tol).any()
    ):
        raise OptimisationError("long-only max Sharpe solution fails the KKT conditions")
    return w
