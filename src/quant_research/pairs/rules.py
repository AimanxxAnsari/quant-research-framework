"""s-score entry and exit rules for a spread (Avellaneda and Lee 2010).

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
