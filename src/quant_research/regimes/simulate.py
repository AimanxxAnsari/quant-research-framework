"""Piecewise-constant Gaussian returns with known change days, for change-point tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from quant_research.errors import InvalidParameterError
from quant_research.regimes.base import FloatArray


def piecewise_normal(
    segments: Sequence[tuple[int, float, float]], rng: np.random.Generator
) -> tuple[FloatArray, list[int]]:
    """Returns made of segments (days, mean, sigma), and the first day of every segment
    after the first (the true change days)."""
    if not segments:
        raise InvalidParameterError("need at least one segment")
    parts, changes, day = [], [], 0
    for i, (n, mu, sd) in enumerate(segments):
        if n < 1 or sd <= 0:
            raise InvalidParameterError("each segment needs at least one day and sigma > 0")
        if i:
            changes.append(day)
        parts.append(mu + sd * rng.standard_normal(n))
        day += n
    return np.concatenate(parts), changes
