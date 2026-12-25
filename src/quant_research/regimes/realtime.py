"""Real-time regime probabilities: refit on an expanding window, filter with frozen parameters.

Look-ahead has two layers (ADR-0081). Smoothed probabilities use later returns, so they are
never used here. Filtered probabilities from parameters fitted on the whole sample also leak
the future, through the parameters. So, as in Pillar 11 (ADR-0061):

* at refit origin t_k the model is fitted on returns up to and including t_k;
* its parameters are frozen and the filter is run with them for every origin from t_k to the
  day before the next refit;
* the filtered probability at origin o therefore depends on returns[: o + 1] only.

Each refit warm-starts EM from the previous parameters (much faster, and it keeps the
labels steady); states are re-sorted by variance after every refit anyway. The first refit
uses the cold multi-start fit. A refit that fails keeps the previous parameters, logs a
warning and is marked in the refit table.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant_research.errors import InvalidParameterError, MisalignedDataError
from quant_research.regimes.base import RegimeEstimationError, check_returns
from quant_research.regimes.em import EMConfig, MarkovSwitchingFit, fit_markov_switching
from quant_research.regimes.markov import MarkovSwitchingParams, hamilton_filter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RefitSpec:
    """Schedule for real-time probabilities: first fit on ``min_train`` returns, then refit
    every ``refit_every`` days on all data so far. ``warm_iter`` caps EM at warm refits."""

    min_train: int = 1000
    refit_every: int = 21
    warm_iter: int = 50
    em: EMConfig = field(default_factory=EMConfig)

    def __post_init__(self) -> None:
        if self.min_train < 10 * self.em.k or self.refit_every < 1 or self.warm_iter < 1:
            raise InvalidParameterError(
                "need min_train >= 10 k, refit_every >= 1 and warm_iter >= 1"
            )


@dataclass(frozen=True)
class RealTimeRegimes:
    """``filtered``: P(s_o = j | returns up to o) with parameters fitted up to the last refit
    at or before o; ``next_day``: P(s_{o+1} = j | same information), the forecast a decision at
    the close of o can use. Both are indexed by origin, one column per state (0 = calmest).
    ``refits``: one row per refit date with the parameters used and whether the fit failed."""

    filtered: pd.DataFrame
    next_day: pd.DataFrame
    refits: pd.DataFrame

    @property
    def failed_refits(self) -> int:
        return int(self.refits["failed"].sum())


def _params_row(p: MarkovSwitchingParams) -> dict[str, float]:
    row: dict[str, float] = {}
    for j in range(p.k):
        row[f"mu{j}"] = float(p.means[j])
        row[f"sigma{j}"] = float(p.sigmas[j])
        row[f"p{j}{j}"] = float(p.transition[j, j])
    return row


def _refit(
    x: np.ndarray, prev: MarkovSwitchingParams | None, spec: RefitSpec
) -> MarkovSwitchingFit:
    if prev is None:
        return fit_markov_switching(x, spec.em)
    warm = EMConfig(
        k=spec.em.k, max_iter=spec.warm_iter, tol=spec.em.tol, var_floor=spec.em.var_floor,
        min_state_days=spec.em.min_state_days, n_starts=0, seed=spec.em.seed,
    )  # fmt: skip
    return fit_markov_switching(x, warm, start=prev)


def realtime_probabilities(returns: pd.Series, spec: RefitSpec | None = None) -> RealTimeRegimes:
    """Filtered and next-day state probabilities from every origin from ``min_train - 1`` on."""
    spec = spec or RefitSpec()
    if not isinstance(returns.index, pd.DatetimeIndex) and not isinstance(
        returns.index, pd.RangeIndex
    ):
        raise MisalignedDataError("returns need a DatetimeIndex or a RangeIndex")
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise MisalignedDataError("returns dates must be strictly increasing")
    x = check_returns(returns.to_numpy(dtype=np.float64), spec.min_train)
    k = spec.em.k
    filt, nxt = np.full((x.size, k), np.nan), np.full((x.size, k), np.nan)
    params: MarkovSwitchingParams | None = None
    rows: list[dict[str, object]] = []
    for t in range(spec.min_train - 1, x.size, spec.refit_every):
        failed, n_iter = False, 0
        try:
            fit = _refit(x[: t + 1], params, spec)
            params, n_iter = fit.params, fit.n_iter
        except RegimeEstimationError as err:
            failed = True
            log.warning("refit at %s failed, keeping previous parameters: %s",
                        returns.index[t], err)  # fmt: skip
        rows.append({"date": returns.index[t], "failed": failed, "n_iter": n_iter,
                     **(_params_row(params) if params else {})})  # fmt: skip
        if params is None:
            continue
        end = min(t + spec.refit_every, x.size)  # block of origins t .. end - 1
        res = hamilton_filter(x[:end], params)
        filt[t:end] = res.filtered[t:end]
        # next-day forecast at origin o is the predicted probability for o + 1
        nxt[t : end - 1] = res.predicted[t + 1 : end]
        nxt[end - 1] = np.exp(res.log_next)
    cols = list(range(k))
    first = spec.min_train - 1
    index = returns.index[first:]
    return RealTimeRegimes(
        pd.DataFrame(filt[first:], index=index, columns=cols),
        pd.DataFrame(nxt[first:], index=index, columns=cols),
        pd.DataFrame(rows).set_index("date"),
    )
