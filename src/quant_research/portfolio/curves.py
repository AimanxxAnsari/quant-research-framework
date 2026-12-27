"""Nelson-Siegel and Nelson-Siegel-Svensson yield curves: values, par yields and fits.

Conventions (as in Gurkaynak, Sack and Wright 2007, "GSW"):

* maturities n in years; zero-coupon yields in percent, continuously compounded;
* decay parameters as times tau_1, tau_2 in years (lambda = 1 / tau in Diebold and Li 2006);
* par yields in percent, coupon-equivalent with semiannual coupons.

The Svensson curve is

    y(n) = b0 + b1 g(n / t1) + b2 [g(n / t1) - exp(-n / t1)] + b3 [g(n / t2) - exp(-n / t2)],
    g(x) = (1 - exp(-x)) / x,

and Nelson-Siegel is the same with b3 = 0. The loadings come from
``pairs.simulate.nelson_siegel_loadings`` (one shared definition in the repo).

Fits. With the taus fixed the curve is linear in the betas, so they come from OLS. Fixed-decay
fits (Diebold and Li) stop there. Full fits profile the taus: a grid search, then Nelder-Mead
on log taus, with OLS betas at every step; tau_2 is kept above tau_1 so the two humps cannot
swap. Fitting par yields needs the betas inside the bond pricing, so it is a nonlinear least
squares on all six parameters, started from the zero-yield fit. Without identification (tau_1
close to tau_2) the parameters can be wild while the curve is fine, so tests compare fitted
yields, not parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares, minimize

from quant_research.errors import InvalidParameterError, MisalignedDataError, MissingValuesError
from quant_research.pairs.simulate import nelson_siegel_loadings
from quant_research.portfolio.errors import EstimationError

BAD_RESIDUAL = 1e6  # percent; returned for parameters with no finite curve

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
Quote = Literal["zero", "par"]
DIEBOLD_LI_TAU = 1.0 / (0.0609 * 12)  # their lambda 0.0609 per month, as a time in years
TAU_GRID = tuple(float(x) for x in np.geomspace(0.2, 20.0, 25))
MIN_TAU_RATIO = 1.1  # tau_2 >= 1.1 tau_1 in full Svensson fits


@dataclass(frozen=True)
class CurveParams:
    """Betas in percent and decay times in years. Nelson-Siegel has b3 = 0 and tau2 = None."""

    b0: float
    b1: float
    b2: float
    b3: float = 0.0
    tau1: float = DIEBOLD_LI_TAU
    tau2: float | None = None

    def __post_init__(self) -> None:
        if not self.tau1 > 0 or (self.tau2 is not None and not self.tau2 > 0):
            raise InvalidParameterError("decay times must be positive")
        if self.tau2 is None and self.b3 != 0.0:
            raise InvalidParameterError("b3 needs a second decay time tau2")

    @property
    def betas(self) -> FloatArray:
        return np.array([self.b0, self.b1, self.b2, self.b3])


@dataclass(frozen=True)
class CurveFit:
    """Fitted parameters, residuals (quote minus fit, percent) and their root mean square."""

    params: CurveParams
    residuals: FloatArray
    rmse: float


def _maturities(maturities: npt.ArrayLike) -> FloatArray:
    n = np.asarray(maturities, dtype=float)
    if n.ndim != 1 or n.size == 0 or not np.isfinite(n).all() or float(n.min()) <= 0.0:
        raise InvalidParameterError("maturities must be a non-empty 1-d array of positive years")
    return n


def loadings(maturities: npt.ArrayLike, tau1: float, tau2: float | None = None) -> FloatArray:
    """(maturities, 3) Nelson-Siegel or (maturities, 4) Svensson loadings."""
    n = _maturities(maturities)
    base = nelson_siegel_loadings(n, 1.0 / tau1)
    if tau2 is None:
        return base
    return np.column_stack([base, nelson_siegel_loadings(n, 1.0 / tau2)[:, 2]])


def zero_yields(params: CurveParams, maturities: npt.ArrayLike) -> FloatArray:
    """Zero-coupon yields in percent, continuously compounded."""
    load = loadings(maturities, params.tau1, params.tau2)
    out: FloatArray = load @ params.betas[: load.shape[1]]
    return out


def discount(params: CurveParams, maturities: npt.ArrayLike) -> FloatArray:
    """Discount factors exp(-y(n) n / 100)."""
    n = _maturities(maturities)
    out: FloatArray = np.exp(-zero_yields(params, n) * n / 100.0)
    return out


def par_yields(params: CurveParams, maturities: npt.ArrayLike) -> FloatArray:
    """Coupon-equivalent par yields in percent with semiannual coupons:
    c(n) = 200 (1 - d(n)) / sum_{k=1..2n} d(k / 2), the GSW definition. Maturities of half a
    year or less pay once at maturity, so c = 100 (1 / d(n) - 1) / n."""
    n = _maturities(maturities)
    out = np.empty_like(n)
    with np.errstate(over="ignore", under="ignore"):
        d_all = discount(params, np.r_[n, np.arange(1, round(2.0 * float(n.max())) + 1) / 2.0])
    if not (np.isfinite(d_all).all() and (d_all > 0.0).all()):
        raise InvalidParameterError("these parameters give a zero or infinite discount factor")
    for i, m in enumerate(n):
        if m <= 0.5:
            out[i] = 100.0 * (1.0 / float(discount(params, [m])[0]) - 1.0) / m
            continue
        if not np.isclose(2.0 * m, round(2.0 * m)):
            raise InvalidParameterError(f"par maturities above 0.5 must be whole half years: {m}")
        times = np.arange(1, round(2.0 * m) + 1) / 2.0
        d = discount(params, times)
        out[i] = 200.0 * (1.0 - d[-1]) / float(d.sum())
    return out


def _check_quotes(
    maturities: npt.ArrayLike, quotes: npt.ArrayLike, k: int
) -> tuple[FloatArray, FloatArray]:
    n = _maturities(maturities)
    y = np.asarray(quotes, dtype=float)
    if y.shape != n.shape:
        raise MisalignedDataError("one quote per maturity")
    if not np.isfinite(y).all():
        raise MissingValuesError("quotes contain NaN")
    if len(n) <= k:
        raise InvalidParameterError(f"need more than {k} maturities to fit {k} parameters")
    return n, y


def _ols(n: FloatArray, y: FloatArray, tau1: float, tau2: float | None) -> CurveFit:
    load = loadings(n, tau1, tau2)
    beta, *_ = np.linalg.lstsq(load, y, rcond=None)
    b = [float(v) for v in beta] + [0.0] * (4 - len(beta))
    params = CurveParams(b[0], b[1], b[2], b[3], tau1, tau2)
    resid = y - load @ beta
    return CurveFit(params, resid, float(np.sqrt(np.mean(resid**2))))


def fit_fixed(maturities: npt.ArrayLike, yields: npt.ArrayLike, tau1: float = DIEBOLD_LI_TAU,
              tau2: float | None = None) -> CurveFit:  # fmt: skip
    """OLS betas with the decay times fixed (Diebold and Li 2006 for Nelson-Siegel)."""
    n, y = _check_quotes(maturities, yields, 3 if tau2 is None else 4)
    return _ols(n, y, tau1, tau2)


def fit_nelson_siegel(maturities: npt.ArrayLike, yields: npt.ArrayLike) -> CurveFit:
    """Nelson-Siegel to zero yields: grid over tau_1, then a bounded refinement."""
    n, y = _check_quotes(maturities, yields, 4)
    best = min(TAU_GRID, key=lambda t: _ols(n, y, t, None).rmse)

    def rmse(a: FloatArray) -> float:
        return _ols(n, y, float(np.exp(a[0])), None).rmse

    res = minimize(rmse, np.array([np.log(best)]), method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14})  # fmt: skip
    if not res.success:
        raise EstimationError(f"Nelson-Siegel fit did not converge: {res.message}")
    return _ols(n, y, float(np.exp(res.x[0])), None)


def _taus(x: FloatArray) -> tuple[float, float]:
    t1 = float(np.exp(x[0]))
    return t1, t1 * (MIN_TAU_RATIO + float(np.exp(x[1])))


def fit_svensson(maturities: npt.ArrayLike, yields: npt.ArrayLike) -> CurveFit:
    """Svensson to zero yields: (tau_1, tau_2) grid with tau_2 >= 1.1 tau_1, then Nelder-Mead
    on transformed taus, OLS betas throughout."""
    n, y = _check_quotes(maturities, yields, 6)
    pairs = [(a, b) for a in TAU_GRID for b in TAU_GRID if b >= MIN_TAU_RATIO * a]
    t1, t2 = min(pairs, key=lambda p: _ols(n, y, p[0], p[1]).rmse)
    start = np.array([np.log(t1), np.log(max(t2 / t1 - MIN_TAU_RATIO, 1e-3))])

    def rmse(x: FloatArray) -> float:
        return _ols(n, y, *_taus(x)).rmse

    res = minimize(rmse, start, method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})  # fmt: skip
    if not res.success:
        raise EstimationError(f"Svensson fit did not converge: {res.message}")
    return _ols(n, y, *_taus(np.asarray(res.x)))


def fit_svensson_par(maturities: npt.ArrayLike, par: npt.ArrayLike) -> CurveFit:
    """Svensson to par yields (semiannual coupons) by nonlinear least squares on all six
    parameters, started from a zero-yield fit of the same numbers."""
    n, y = _check_quotes(maturities, par, 6)
    start = fit_svensson(n, y).params
    assert start.tau2 is not None  # a Svensson fit always has one

    def unpack(x: FloatArray) -> CurveParams:
        t1, t2 = _taus(x[4:])
        return CurveParams(float(x[0]), float(x[1]), float(x[2]), float(x[3]), t1, t2)

    def resid(x: FloatArray) -> FloatArray:
        # the optimiser may try decays so extreme that a discount factor under- or overflows;
        # a large residual sends it back instead of crashing the fit
        try:
            out: FloatArray = par_yields(unpack(x), n) - y
        except InvalidParameterError:
            return np.full(len(n), BAD_RESIDUAL)
        return out

    x0 = np.array([*start.betas, np.log(start.tau1),
                   np.log(max(start.tau2 / start.tau1 - MIN_TAU_RATIO, 1e-3))])  # fmt: skip
    res = least_squares(resid, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20_000)
    if not res.success:
        raise EstimationError(f"par-yield Svensson fit did not converge: {res.message}")
    params = unpack(np.asarray(res.x))
    r = y - par_yields(params, n)
    return CurveFit(params, r, float(np.sqrt(np.mean(r**2))))
