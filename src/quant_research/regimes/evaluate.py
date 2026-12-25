"""Scoring regime estimates against simulated data where the true states are known.

Definitions (ADR-0081):

* A **switch** happens on day tau when s_tau != s_{tau-1}. Only switches into a spell that
  lasts at least ``min_spell`` days are scored, so a one-day blip does not count as a regime.
* The **detection delay** of a probability series p_t(j) for a switch into state j on day tau
  is the smallest d >= 0 with p_{tau+d}(j) > threshold, counted while the new spell lasts.
  If the spell ends first the switch is **missed** (NaN delay). With filtered probabilities
  d = 0 means the switch was seen at the close of the day it happened.
* **Accuracy** is the share of days where the most probable state is the true one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.regimes.base import FloatArray, IntArray


@dataclass(frozen=True)
class Switch:
    """A true switch on day ``day`` from state ``old`` to ``new``, whose spell lasts ``length``."""

    day: int
    old: int
    new: int
    length: int


def switches(states: npt.ArrayLike, min_spell: int = 1) -> list[Switch]:
    """Every switch in a state path whose new spell lasts at least ``min_spell`` days."""
    s = np.asarray(states, dtype=np.int64)
    if s.ndim != 1:
        raise InvalidParameterError("states must be one-dimensional")
    if min_spell < 1:
        raise InvalidParameterError("min_spell must be at least 1")
    days = np.flatnonzero(s[1:] != s[:-1]) + 1
    ends = np.append(days[1:], s.size)
    return [
        Switch(int(d), int(s[d - 1]), int(s[d]), int(e - d))
        for d, e in zip(days, ends, strict=True)
        if e - d >= min_spell
    ]


def detection_delays(
    probs: npt.ArrayLike,
    states: npt.ArrayLike,
    threshold: float = 0.5,
    min_spell: int = 10,
) -> list[tuple[Switch, float]]:
    """Each scored switch with its detection delay in days (NaN if missed)."""
    p = np.asarray(probs, dtype=np.float64)
    s = np.asarray(states, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] != s.size:
        raise MisalignedDataError("probs must be (T, k) with T equal to the number of states")
    if not 0 < threshold < 1:
        raise InvalidParameterError("threshold must be in (0, 1)")
    out: list[tuple[Switch, float]] = []
    for sw in switches(s, min_spell):
        seen = np.flatnonzero(p[sw.day : sw.day + sw.length, sw.new] > threshold)
        out.append((sw, float(seen[0]) if seen.size else float("nan")))
    return out


def accuracy(probs: npt.ArrayLike, states: npt.ArrayLike) -> float:
    """Share of days where argmax_j p_t(j) equals the true state."""
    p = np.asarray(probs, dtype=np.float64)
    s: IntArray = np.asarray(states, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] != s.size:
        raise MisalignedDataError("probs must be (T, k) with T equal to the number of states")
    return float(np.mean(np.argmax(p, axis=1) == s))


def event_average(
    series: npt.ArrayLike, events: npt.ArrayLike, before: int, after: int
) -> FloatArray:
    """Average of ``series`` from ``before`` days before to ``after`` days after each event day
    (events too close to either end are skipped). Shape (before + after + 1,)."""
    x = np.asarray(series, dtype=np.float64)
    ev = [int(e) for e in np.asarray(events) if e - before >= 0 and e + after < x.size]
    if not ev:
        raise InvalidParameterError("no event has a full window inside the series")
    return np.asarray(np.mean([x[e - before : e + after + 1] for e in ev], axis=0))
