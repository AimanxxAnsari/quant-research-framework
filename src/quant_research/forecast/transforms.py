"""Turn the raw input values of a resolution into the forecast's target (ADR-0073).

A target can need more than one observation: a year-on-year change needs two, a variance over
h days needs h + 1 prices. The rule names the observation dates and one transform from this
short list; the inputs come in date order, each at its own first release.

| transform | dates | outcome |
|---|---|---|
| ``level`` | 1 | x_0 |
| ``difference`` | 2 | x_1 - x_0 |
| ``pct_change`` | 2 | 100 (x_1 / x_0 - 1), percent; x_0 must be non-zero |
| ``sum_sq_log_returns`` | 2 or more | sum of (ln x_i - ln x_(i-1))^2; positive prices |

``sum_sq_log_returns`` over h + 1 prices is the Pillar 11 variance target (ADR-0061): the sum
of squared daily log returns, as a decimal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from quant_research.forecast.errors import InvalidForecastError

Transform = Literal["level", "difference", "pct_change", "sum_sq_log_returns"]
TRANSFORMS: tuple[Transform, ...] = ("level", "difference", "pct_change", "sum_sq_log_returns")


def dates_needed(transform: Transform, n: int) -> bool:
    """Whether ``n`` observation dates is the right number for ``transform``."""
    if transform == "level":
        return n == 1
    if transform in ("difference", "pct_change"):
        return n == 2
    return n >= 2


def apply_transform(transform: Transform, values: Sequence[float]) -> float:
    """The target value from input values in date order. Raises on impossible inputs."""
    if transform not in TRANSFORMS:
        raise InvalidForecastError(f"unknown transform {transform!r}; known: {TRANSFORMS}")
    if not dates_needed(transform, len(values)):
        raise InvalidForecastError(f"{transform} cannot use {len(values)} values")
    if not all(math.isfinite(v) for v in values):
        raise InvalidForecastError("transform inputs must be finite")
    if transform == "level":
        return float(values[0])
    if transform == "difference":
        return float(values[1] - values[0])
    if transform == "pct_change":
        if values[0] == 0:
            raise InvalidForecastError("pct_change from a base of zero is undefined")
        return 100.0 * (values[1] / values[0] - 1.0)
    if any(v <= 0 for v in values):
        raise InvalidForecastError("sum_sq_log_returns needs positive prices")
    logs = [math.log(v) for v in values]
    return math.fsum((b - a) ** 2 for a, b in zip(logs, logs[1:], strict=False))
