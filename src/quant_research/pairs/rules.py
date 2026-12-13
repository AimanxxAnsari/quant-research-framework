"""Entry and exit rules for a spread: s-score (Avellaneda and Lee 2010), distance method and a
stop-loss layer.

Position +1 means long the spread (long y, short beta x); -1 short the spread.

    flat  -> short   when s >  open        flat -> long    when s < -open
    short -> flat    when s <  close       long -> flat    when s > -close
    any   -> flat    when |s| > stop       (if a stop is set; no re-entry until |s| < open)

Avellaneda and Lee open at 1.25 and close at 0.75 (short) or 0.5 (long); one symmetric close
level is used here. The position decided on day t applies to the return from t to t + 1: the
caller lags it, the rule never sees the future. Missing scores (NaN) close any position.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SScoreRule:
    """Thresholds in units of the equilibrium standard deviation."""

    open: float = 1.25
    close: float = 0.5
    stop: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.close < self.open:
            raise InvalidParameterError("need 0 <= close < open")
        if self.stop is not None and not self.stop > self.open:
            raise InvalidParameterError("stop must be above open")

    def positions(self, s: npt.ArrayLike) -> FloatArray:
        """Target position after seeing s_t, for every day."""
        score = np.asarray(s, dtype=float)
        if score.ndim != 1:
            raise InvalidParameterError("s must be one-dimensional")
        stop = math.inf if self.stop is None else self.stop
        out = np.zeros(len(score))
        pos, stopped = 0.0, False
        for t, st in enumerate(score):
            if not math.isfinite(st):
                pos, stopped = 0.0, False
            elif abs(st) > stop:
                pos, stopped = 0.0, True
            elif stopped:
                stopped = abs(st) >= self.open  # wait until the score is back inside open
            elif pos == 0.0:
                pos = -1.0 if st > self.open else (1.0 if st < -self.open else 0.0)
            elif pos < 0 and st < self.close or pos > 0 and st > -self.close:
                pos = 0.0
            out[t] = pos
        return out


@dataclass(frozen=True)
class DistanceRule:
    """Distance-method rule (Gatev, Goetzmann and Rouwenhorst 2006) on a spread d.

    Open short (-1) when d - m > k sd and long (+1) when d - m < -k sd, with m and sd from the
    formation window; close when d crosses back through m. Missing values close the position.
    """

    k: float = 2.0

    def __post_init__(self) -> None:
        if not self.k > 0:
            raise InvalidParameterError("k must be positive")

    def positions(self, d: npt.ArrayLike, mean: float, sd: float) -> FloatArray:
        x = np.asarray(d, dtype=float)
        if x.ndim != 1:
            raise InvalidParameterError("d must be one-dimensional")
        if not (math.isfinite(mean) and math.isfinite(sd) and sd > 0):
            raise InvalidParameterError("need a finite mean and a positive sd")
        out, pos = np.zeros(len(x)), 0.0
        for t, dt in enumerate(x):
            if not math.isfinite(dt):
                pos = 0.0
            elif pos < 0 and dt <= mean or pos > 0 and dt >= mean:
                pos = 0.0
            elif pos == 0.0:
                gap = dt - mean
                pos = -1.0 if gap > self.k * sd else (1.0 if gap < -self.k * sd else 0.0)
            out[t] = pos
        return out


def with_stop(base: npt.ArrayLike, z: npt.ArrayLike, stop: float = 4.0) -> FloatArray:
    """Add a stop-loss exit to a rule's positions (spread convention, +1 = long the spread).

    A long position is stopped at the first close with z <= -stop and a short one at z >= stop,
    that is, once the standardised spread has moved far against the trade. After a stop the
    output stays flat until the base rule itself goes flat (its own close condition, a missing
    signal or the end of the period), so a stopped trade is not reopened the next day.
    """
    b, zz = np.asarray(base, dtype=float), np.asarray(z, dtype=float)
    if b.shape != zz.shape or b.ndim != 1:
        raise InvalidParameterError("base and z must be 1-d and the same length")
    if not stop > 0:
        raise InvalidParameterError("stop must be positive")
    out, stopped = np.zeros(len(b)), False
    for t, (bt, zt) in enumerate(zip(b, zz, strict=True)):
        if bt == 0.0:
            stopped = False
        elif not stopped and math.isfinite(zt) and -bt * zt >= stop:
            stopped = True
        out[t] = 0.0 if stopped else bt
    return out
