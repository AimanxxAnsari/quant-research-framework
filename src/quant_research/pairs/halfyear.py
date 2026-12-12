"""Signals for one asset and one trading half-year, as pre-registered (PREREGISTRATION.md 4).

Every function takes the formation window (the ``n_form`` days before the half-year) followed
by the half-year's trading days, fits everything on the formation window only, and returns,
for each trial, daily positions on the trading days in two versions: the rule as registered
and its stop-loss twin. Positions are in spread convention (+1 = long the spread) for FX and
in curve convention (+1 = long the belly, short the wings, gains when b falls) for butterflies.

Timing: the position on trading day t is decided at that day's close from data up to t; the
engine fills it at the next close. Every position is forced flat on the last two trading days
so the exit fills by the half-year's last close and no return spills into the next period.

Units: log prices (FX) and yields in decimals (curve); days are trading days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import EmptySeriesError, InvalidParameterError
from quant_research.pairs.copula import CopulaRule, ecdf_transform, fit_copulas
from quant_research.pairs.curve import butterfly_bond_weights, par_modified_duration
from quant_research.pairs.hedge import fit_kalman, kalman_hedge
from quant_research.pairs.ou import rolling_s_score
from quant_research.pairs.pca import butterfly_weights, fit_curve_pca
from quant_research.pairs.rules import DistanceRule, SScoreRule, with_stop

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class RuleGrid:
    """Pre-registered settings (section 4) and the stop-loss twin's level."""

    distance_k: float = 2.0
    s_window: int = 60
    max_half_life: float = 30.0
    s_open: tuple[float, ...] = (1.25, 2.0)
    s_close: float = 0.5
    copula_entry: tuple[float, ...] = (0.05, 0.10)
    stop: float = 4.0
    kalman_burn_in: int = 20


GRID = RuleGrid()


@dataclass(frozen=True)
class TrialSignal:
    """Positions on the trading days without and with the stop, and the hedge ratio used for
    sizing on each day (FX only; ones for the curve)."""

    plain: FloatArray
    stopped: FloatArray
    beta: FloatArray


@dataclass(frozen=True)
class CurveHalfYear:
    signals: dict[str, TrialSignal]
    bond_weights: FloatArray  # index weights of a +1 position, gross 1
    durations: FloatArray  # modified durations at the formation-end yields
    yield_weights: FloatArray  # w with belly +1


def _flat_end(pos: FloatArray) -> FloatArray:
    out = pos.copy()
    out[-2:] = 0.0
    return out


def _signal(base: FloatArray, z: FloatArray, beta: FloatArray, stop: float,
            sign: float = 1.0) -> TrialSignal:  # fmt: skip
    plain = _flat_end(base) * sign
    stopped = _flat_end(with_stop(base, z, stop)) * sign
    return TrialSignal(plain + 0.0, stopped + 0.0, beta)


def _scores(spread: FloatArray, n_form: int, g: RuleGrid) -> FloatArray:
    """s-score on each trading day; the 60-day window may reach back into formation."""
    start = n_form - g.s_window + 1
    if start < 0:
        raise InvalidParameterError("formation window is shorter than the s-score window")
    s = rolling_s_score(spread[start:], g.s_window, max_half_life=g.max_half_life)
    return s[g.s_window - 1 :]


def _check(n_form: int, total: int, g: RuleGrid) -> None:
    if n_form < max(g.s_window, 100):
        raise InvalidParameterError("formation window too short")
    if total - n_form < 3:
        raise EmptySeriesError("need at least three trading days")


def fx_half_year(ly: npt.ArrayLike, lx: npt.ArrayLike, n_form: int,
                 g: RuleGrid = GRID) -> dict[str, TrialSignal]:  # fmt: skip
    """The seven FX trials for pair (y, x): distance, s-score (static and Kalman hedge, two
    open levels) and copula (two entry levels). Inputs are log USD prices."""
    y, x = np.asarray(ly, dtype=float), np.asarray(lx, dtype=float)
    _check(n_form, len(y), g)
    yf, xf = y[:n_form], x[:n_form]
    beta, alpha = np.polyfit(xf, yf, 1)
    ones = np.ones(len(y) - n_form)
    static_beta = beta * ones
    out: dict[str, TrialSignal] = {}

    d = (y - y[0]) - (x - x[0])
    m, sd = float(d[:n_form].mean()), float(d[:n_form].std(ddof=1))
    dz = (d[n_form:] - m) / sd
    out["distance"] = _signal(DistanceRule(g.distance_k).positions(d[n_form:], m, sd), dz,
                              static_beta, g.stop)  # fmt: skip

    spread = y - alpha - beta * x
    s_static = _scores(spread, n_form, g)
    noise = fit_kalman(yf, xf, burn_in=g.kalman_burn_in)
    h = kalman_hedge(y, x, noise, burn_in=g.kalman_burn_in)
    k_spread = y - h.alpha - h.beta * x
    s_kalman = _scores(k_spread[g.kalman_burn_in :], n_form - g.kalman_burn_in, g)
    for o in g.s_open:
        rule = SScoreRule(open=o, close=g.s_close)
        out[f"sscore static {o:g}"] = _signal(rule.positions(s_static), s_static,
                                              static_beta, g.stop)  # fmt: skip
        out[f"sscore kalman {o:g}"] = _signal(rule.positions(s_kalman), s_kalman,
                                              h.beta[n_form:], g.stop)  # fmt: skip

    ry, rx = np.diff(y), np.diff(x)
    ryf, rxf = ry[: n_form - 1], rx[: n_form - 1]
    cop = fit_copulas(ryf, rxf)[0]
    u, v = ecdf_transform(ryf, ry[n_form - 1 :]), ecdf_transform(rxf, rx[n_form - 1 :])
    h_yx, h_xy = cop.h(u, v), cop.h(v, u)
    sm, ssd = float(spread[:n_form].mean()), float(spread[:n_form].std(ddof=1))
    sz = (spread[n_form:] - sm) / ssd
    for e in g.copula_entry:
        pos = CopulaRule(entry=e).positions(h_yx, h_xy)
        out[f"copula {e:g}"] = _signal(pos, sz, static_beta, g.stop)
    return out


def curve_half_year(yields: npt.ArrayLike, maturities: npt.ArrayLike, n_form: int,
                    g: RuleGrid = GRID) -> CurveHalfYear:  # fmt: skip
    """The three butterfly trials (distance; s-score at two open levels). ``yields`` is
    (days, 3) in decimals with columns (wing, belly, wing)."""
    yy = np.asarray(yields, dtype=float)
    mats = np.asarray(maturities, dtype=float)
    if yy.ndim != 2 or yy.shape[1] != 3 or mats.shape != (3,):
        raise InvalidParameterError("need three yield columns and three maturities")
    _check(n_form, len(yy), g)
    fit = fit_curve_pca(yy[:n_form], k=2)
    w = butterfly_weights(fit.loadings, wings=(0, 2), belly=1)
    b = yy @ w
    m, sd = float(b[:n_form].mean()), float(b[:n_form].std(ddof=1))
    bz = (b[n_form:] - m) / sd
    ones = np.ones(len(yy) - n_form)
    # rules run in spread terms on b; a +1 curve position profits when b falls, so negate
    signals = {"distance": _signal(DistanceRule(g.distance_k).positions(b[n_form:], m, sd), bz,
                                   ones, g.stop, sign=-1.0)}  # fmt: skip
    s = _scores(b, n_form, g)
    for o in g.s_open:
        pos = SScoreRule(open=o, close=g.s_close).positions(s)
        signals[f"sscore {o:g}"] = _signal(pos, s, ones, g.stop, sign=-1.0)
    dur = par_modified_duration(yy[n_form - 1], mats)
    return CurveHalfYear(signals, butterfly_bond_weights(w, dur), dur, w)


def fx_weights(position: npt.ArrayLike, beta: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Weights on y and x for a spread position, gross 1: p / (1 + |b|) and -p b / (1 + |b|)."""
    p, b = np.asarray(position, dtype=float), np.asarray(beta, dtype=float)
    scale = 1.0 + np.abs(b)
    wy, wx = p / scale, -p * b / scale
    return np.where(p == 0, 0.0, wy), np.where(p == 0, 0.0, wx)
