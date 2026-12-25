"""Allocation methods: an estimator and a weighting rule, applied to a window of returns.

Each method takes a (periods, assets) array of simple returns known at the decision and
returns fully invested weights. The estimators live in ``covariance`` and ``means``, the rules
in ``weights`` and ``hrp``. ``standard_methods`` is the set agreed for Pillar 10 (ADR-0050).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from quant_research.errors import InvalidParameterError
from quant_research.portfolio import covariance as cv
from quant_research.portfolio.hrp import hrp_weights
from quant_research.portfolio.means import bayes_stein_mean, sample_mean
from quant_research.portfolio.weights import (
    equal_risk_contribution,
    equal_weight,
    inverse_vol,
    mean_variance,
    min_variance,
)

FloatArray = npt.NDArray[np.float64]
Estimator = Literal["sample", "ewma", "ledoit_wolf", "oas"]
MeanEstimator = Literal["sample", "bayes_stein"]
DEFAULT_RISK_AVERSION = 5.0


def estimate_cov(returns: npt.ArrayLike, estimator: Estimator) -> FloatArray:
    """Covariance of ``returns`` by the named estimator."""
    if estimator == "sample":
        return cv.sample_cov(returns)
    if estimator == "ewma":
        return cv.ewma_cov(returns)
    if estimator == "ledoit_wolf":
        return cv.ledoit_wolf(returns).covariance
    if estimator == "oas":
        return cv.oas(returns).covariance
    raise InvalidParameterError(f"unknown covariance estimator {estimator!r}")


def estimate_mean(returns: npt.ArrayLike, estimator: MeanEstimator) -> FloatArray:
    """Expected returns of ``returns`` by the named estimator."""
    if estimator == "sample":
        return sample_mean(returns)
    if estimator == "bayes_stein":
        return bayes_stein_mean(returns).mean
    raise InvalidParameterError(f"unknown mean estimator {estimator!r}")


class Allocator(Protocol):
    """Turns a window of returns into weights summing to one."""

    @property
    def name(self) -> str: ...

    def weights(self, returns: npt.ArrayLike) -> FloatArray: ...


@dataclass(frozen=True)
class EqualWeight:
    name: str = "1/N"

    def weights(self, returns: npt.ArrayLike) -> FloatArray:
        return equal_weight(cv.check_returns(returns).shape[1])


@dataclass(frozen=True)
class InverseVolatility:
    name: str = "inverse vol"
    estimator: Estimator = "sample"

    def weights(self, returns: npt.ArrayLike) -> FloatArray:
        return inverse_vol(estimate_cov(returns, self.estimator))


@dataclass(frozen=True)
class MinimumVariance:
    name: str = "min variance"
    estimator: Estimator = "sample"
    long_only: bool = True

    def weights(self, returns: npt.ArrayLike) -> FloatArray:
        return min_variance(estimate_cov(returns, self.estimator), self.long_only)


@dataclass(frozen=True)
class MeanVariance:
    name: str = "mean-variance"
    estimator: Estimator = "sample"
    mean_estimator: MeanEstimator = "sample"
    risk_aversion: float = DEFAULT_RISK_AVERSION
    long_only: bool = True

    def weights(self, returns: npt.ArrayLike) -> FloatArray:
        mu = estimate_mean(returns, self.mean_estimator)
        cov = estimate_cov(returns, self.estimator)
        return mean_variance(mu, cov, self.risk_aversion, self.long_only)


@dataclass(frozen=True)
class EqualRiskContribution:
    name: str = "ERC"
    estimator: Estimator = "sample"

    def weights(self, returns: npt.ArrayLike) -> FloatArray:
        return equal_risk_contribution(estimate_cov(returns, self.estimator))


@dataclass(frozen=True)
class HierarchicalRiskParity:
    name: str = "HRP"
    estimator: Estimator = "sample"

    def weights(self, returns: npt.ArrayLike) -> FloatArray:
        return hrp_weights(estimate_cov(returns, self.estimator))


def standard_methods(long_only: bool = True) -> tuple[Allocator, ...]:
    """The eight methods agreed for Pillar 10 (ADR-0050), 1/N first as the benchmark."""
    return (
        EqualWeight(),
        InverseVolatility(),
        MinimumVariance("min variance (sample)", "sample", long_only),
        MinimumVariance("min variance (Ledoit-Wolf)", "ledoit_wolf", long_only),
        MinimumVariance("min variance (OAS)", "oas", long_only),
        MeanVariance("shrunk mean-variance", "ledoit_wolf", "bayes_stein", long_only=long_only),
        EqualRiskContribution(),
        HierarchicalRiskParity(),
    )
