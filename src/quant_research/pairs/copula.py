"""Copula pair signals (Liew and Wu 2013; Xie, Liew, Wu and Zou 2016).

Daily log returns of the two legs are turned into uniforms with the empirical CDF of a formation
window (pseudo-observations u = rank / (n + 1)). A one-parameter (or, for Student-t, two-parameter)
copula is fitted by maximum pseudo-likelihood, and the family with the lowest AIC is kept. On a
later day the conditional probabilities

    h(u | v) = P(U <= u | V = v),    h(v | u) = P(V <= v | U = u)

say how unusual one leg's return is given the other's. h(u | v) near 0 with h(v | u) near 1 means
y fell a lot relative to x: buy y, sell x.

Families (all exchangeable, so h(v | u) is the same function with the arguments swapped):

    gaussian   rho in (-1, 1)          tau = 2 asin(rho) / pi
    student_t  rho, nu > 2             tau = 2 asin(rho) / pi    (tail dependence)
    clayton    theta > 0               tau = theta / (theta + 2)  (lower tail)
    gumbel     theta >= 1              tau = 1 - 1 / theta        (upper tail)
    frank      theta != 0              tau = 1 - 4 (1 - D1(theta)) / theta

Clayton and Gumbel only describe positive dependence and are skipped when the sample Kendall tau
is not positive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy import integrate, optimize, special, stats

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.pairs.screen import _check_pair

FloatArray = npt.NDArray[np.float64]
FAMILIES = ("gaussian", "student_t", "clayton", "gumbel", "frank")
EPS = 1e-10


@dataclass(frozen=True)
class Copula:
    """A fitted or chosen copula. ``nu`` is used by student_t only."""

    family: str
    theta: float
    nu: float = math.inf
    loglik: float = field(default=float("nan"), compare=False)

    def __post_init__(self) -> None:
        f, th = self.family, self.theta
        if f not in FAMILIES:
            raise InvalidParameterError(f"family must be one of {FAMILIES}")
        if f in ("gaussian", "student_t") and not -1 < th < 1:
            raise InvalidParameterError("rho must be in (-1, 1)")
        if f == "student_t" and not 2 < self.nu < math.inf:
            raise InvalidParameterError("nu must be above 2 and finite")
        if f == "clayton" and not th > 0:
            raise InvalidParameterError("clayton theta must be positive")
        if f == "gumbel" and not th >= 1:
            raise InvalidParameterError("gumbel theta must be at least 1")
        if f == "frank" and (th == 0 or not math.isfinite(th)):
            raise InvalidParameterError("frank theta must be non-zero and finite")

    @property
    def n_params(self) -> int:
        return 2 if self.family == "student_t" else 1

    @property
    def aic(self) -> float:
        return 2 * self.n_params - 2 * self.loglik

    def tau(self) -> float:
        """Kendall's tau implied by the parameters."""
        th = self.theta
        if self.family in ("gaussian", "student_t"):
            return 2.0 * math.asin(th) / math.pi
        if self.family == "clayton":
            return th / (th + 2.0)
        if self.family == "gumbel":
            return 1.0 - 1.0 / th
        d1 = integrate.quad(lambda t: t / math.expm1(t) if t != 0 else 1.0, 0.0, th)[0] / th
        return 1.0 - 4.0 * (1.0 - d1) / th

    def logpdf(self, u: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """Log copula density at (u, v) in (0, 1)^2."""
        uu, vv = _uniforms(u, v)
        return np.asarray(_LOGPDF[self.family](self, uu, vv), dtype=float)

    def h(self, u: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """P(U <= u | V = v)."""
        uu, vv = _uniforms(u, v)
        out = np.clip(np.asarray(_H[self.family](self, uu, vv), dtype=float), 0.0, 1.0)
        return np.asarray(out, dtype=float)


def _uniforms(u: npt.ArrayLike, v: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    uu, vv = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if uu.shape != vv.shape:
        raise MisalignedDataError("u and v must have the same shape")
    if np.any(~((uu > 0) & (uu < 1))) or np.any(~((vv > 0) & (vv < 1))):
        raise InvalidParameterError("u and v must lie strictly inside (0, 1)")
    return uu, vv


# ------------------------------------------------------------------ densities


def _gauss_logpdf(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    x, y, r = special.ndtri(u), special.ndtri(v), c.theta
    out = -0.5 * np.log1p(-r * r) - (r * r * (x * x + y * y) - 2 * r * x * y) / (2 * (1 - r * r))
    return np.asarray(out, dtype=float)


def _t_logpdf(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    nu, r = c.nu, c.theta
    x, y = stats.t.ppf(u, nu), stats.t.ppf(v, nu)
    const = (special.gammaln((nu + 2) / 2) + special.gammaln(nu / 2)
             - 2 * special.gammaln((nu + 1) / 2) - 0.5 * math.log1p(-r * r))  # fmt: skip
    quad = (x * x + y * y - 2 * r * x * y) / (nu * (1 - r * r))
    marg = np.log1p(x * x / nu) + np.log1p(y * y / nu)
    return np.asarray(const - (nu + 2) / 2 * np.log1p(quad) + (nu + 1) / 2 * marg, dtype=float)


def _clayton_logpdf(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    th = c.theta
    s = u**-th + v**-th - 1.0
    return math.log1p(th) - (th + 1) * (np.log(u) + np.log(v)) - (2 + 1 / th) * np.log(s)


def _gumbel_logpdf(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    th = c.theta
    x, y = -np.log(u), -np.log(v)
    s = x**th + y**th
    a = s ** (1 / th)
    return (-a - np.log(u) - np.log(v) + (th - 1) * (np.log(x) + np.log(y))
            - (2 - 1 / th) * np.log(s) + np.log(a + th - 1))  # fmt: skip


def _frank_logpdf(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    th = c.theta
    e1 = -math.expm1(-th)  # 1 - e^{-theta}
    den = e1 - (-np.expm1(-th * u)) * (-np.expm1(-th * v))
    # at very large theta the denominator underflows to zero; the result is -inf or nan and the
    # fit treats such a point as invalid, so the warning carries no information
    with np.errstate(divide="ignore", invalid="ignore"):
        out = math.log(th * e1) - th * (u + v) - 2 * np.log(np.abs(den))
    return np.asarray(out, dtype=float)


# ------------------------------------------------------------------ h-functions


def _gauss_h(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    r = c.theta
    return special.ndtr((special.ndtri(u) - r * special.ndtri(v)) / math.sqrt(1 - r * r))


def _t_h(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    nu, r = c.nu, c.theta
    x, y = stats.t.ppf(u, nu), stats.t.ppf(v, nu)
    scale = np.sqrt((nu + y * y) * (1 - r * r) / (nu + 1))
    return np.asarray(stats.t.cdf((x - r * y) / scale, nu + 1), dtype=float)


def _clayton_h(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    th = c.theta
    return v ** (-th - 1) * (u**-th + v**-th - 1.0) ** (-1 / th - 1)


def _gumbel_h(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    th = c.theta
    x, y = -np.log(u), -np.log(v)
    s = x**th + y**th
    return np.exp(-(s ** (1 / th))) * s ** (1 / th - 1) * y ** (th - 1) / v


def _frank_h(c: Copula, u: FloatArray, v: FloatArray) -> FloatArray:
    th = c.theta
    a, b = np.expm1(-th * u), np.expm1(-th * v)
    return a * np.exp(-th * v) / (math.expm1(-th) + a * b)


_LOGPDF = {"gaussian": _gauss_logpdf, "student_t": _t_logpdf, "clayton": _clayton_logpdf,
           "gumbel": _gumbel_logpdf, "frank": _frank_logpdf}  # fmt: skip
_H = {"gaussian": _gauss_h, "student_t": _t_h, "clayton": _clayton_h, "gumbel": _gumbel_h,
      "frank": _frank_h}  # fmt: skip


# ------------------------------------------------------------------ sampling and marginals


def sample(c: Copula, n: int, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
    """n draws by conditional inversion: v uniform, then u solves h(u | v) = p (vectorised
    bisection, 60 steps)."""
    v = rng.uniform(EPS, 1 - EPS, n)
    p = rng.uniform(0.0, 1.0, n)
    lo, hi = np.full(n, EPS), np.full(n, 1 - EPS)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = c.h(mid, v) < p
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi), v


def pseudo_obs(x: npt.ArrayLike) -> FloatArray:
    """Ranks / (n + 1): uniforms strictly inside (0, 1)."""
    a = np.asarray(x, dtype=float)
    return np.asarray(stats.rankdata(a) / (len(a) + 1), dtype=float)


def ecdf_transform(formation: npt.ArrayLike, new: npt.ArrayLike) -> FloatArray:
    """Map new values through the formation window's empirical CDF, kept inside
    [1 / (n + 1), n / (n + 1)] so the copula is never evaluated on the boundary."""
    f = np.sort(np.asarray(formation, dtype=float))
    n = len(f)
    ranks = np.searchsorted(f, np.asarray(new, dtype=float), side="right")
    return np.clip(ranks, 1, n) / (n + 1)


# ------------------------------------------------------------------ fitting


def _tau_start(family: str, tau: float) -> float:
    if family in ("gaussian", "student_t"):
        return math.sin(math.pi * tau / 2)
    if family == "clayton":
        return 2 * tau / (1 - tau)
    if family == "gumbel":
        return 1 / (1 - tau)
    lo, hi = (1e-3, 60.0) if tau > 0 else (-60.0, -1e-3)
    return float(optimize.brentq(lambda th: Copula("frank", th).tau() - tau, lo, hi))


def _fit_one(family: str, u: FloatArray, v: FloatArray, tau: float) -> Copula:
    def nll(theta: float, nu: float = math.inf) -> float:
        try:
            ll = Copula(family, theta, nu).logpdf(u, v)
        except InvalidParameterError:
            return 1e12
        return float(-np.sum(ll)) if np.all(np.isfinite(ll)) else 1e12

    if family == "student_t":
        r0 = _tau_start("gaussian", tau)

        def nll_t(z: FloatArray) -> float:
            return nll(math.tanh(float(z[0])), 2.0 + math.exp(float(z[1])))

        start = np.array([math.atanh(r0), math.log(6.0)])
        rt = optimize.minimize(nll_t, start, method="Nelder-Mead")
        r, nu = math.tanh(float(rt.x[0])), 2.0 + math.exp(float(rt.x[1]))
        return Copula(family, r, nu, loglik=-float(rt.fun))
    bounds = {"gaussian": (-0.999, 0.999), "clayton": (1e-4, 50.0), "gumbel": (1.0, 50.0),
              "frank": (1e-4, 80.0) if tau > 0 else (-80.0, -1e-4)}[family]  # fmt: skip
    res = optimize.minimize_scalar(nll, bounds=bounds, method="bounded",
                                   options={"xatol": 1e-6})  # fmt: skip
    return Copula(family, float(res.x), loglik=-float(res.fun))


def fit_copulas(y_returns: npt.ArrayLike, x_returns: npt.ArrayLike) -> list[Copula]:
    """Fit every applicable family to the pseudo-observations of two return series; sorted by
    AIC, best first. Clayton and Gumbel are skipped unless Kendall's tau is positive."""
    y, x = _check_pair(y_returns, x_returns)
    u, v = pseudo_obs(y), pseudo_obs(x)
    tau = float(stats.kendalltau(y, x).statistic)
    if not abs(tau) < 0.99:
        raise InvalidParameterError("the two series are (almost) perfectly dependent")
    families = [f for f in FAMILIES if tau > 0 or f not in ("clayton", "gumbel")]
    if tau == 0:
        families = [f for f in families if f != "frank"]
    fits = [_fit_one(f, u, v, tau) for f in families]
    return sorted(fits, key=lambda c: c.aic)


# ------------------------------------------------------------------ rule


@dataclass(frozen=True)
class CopulaRule:
    """Liew and Wu (2013) style rule on the two conditional probabilities.

    Position +1 = long y, short x. Open +1 when P(U <= u | V = v) < entry and
    P(V <= v | U = u) > 1 - entry (y unusually weak given x); open -1 in the mirror case. Close
    when P(U <= u | V = v) crosses back through 0.5. Missing values close the position."""

    entry: float = 0.05

    def __post_init__(self) -> None:
        if not 0 < self.entry < 0.5:
            raise InvalidParameterError("entry must be in (0, 0.5)")

    def positions(self, h_yx: npt.ArrayLike, h_xy: npt.ArrayLike) -> FloatArray:
        a, b = np.asarray(h_yx, dtype=float), np.asarray(h_xy, dtype=float)
        if a.shape != b.shape or a.ndim != 1:
            raise MisalignedDataError("h_yx and h_xy must be 1-d and the same length")
        out, pos = np.zeros(len(a)), 0.0
        for t in range(len(a)):
            p, q = a[t], b[t]
            if not (math.isfinite(p) and math.isfinite(q)):
                pos = 0.0
            elif pos > 0 and p >= 0.5 or pos < 0 and p <= 0.5:
                pos = 0.0
            elif pos == 0:
                if p < self.entry and q > 1 - self.entry:
                    pos = 1.0
                elif p > 1 - self.entry and q < self.entry:
                    pos = -1.0
            out[t] = pos
        return out
