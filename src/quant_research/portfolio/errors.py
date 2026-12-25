"""Exceptions for the portfolio package, built on the framework's family (``errors.py``).

InvalidParameterError
|-- NotPositiveSemidefiniteError   a covariance matrix with a clearly negative eigenvalue
`-- SingularCovarianceError        a covariance that must be inverted but is not positive
                                   definite (for example fewer observations than assets)
QuantResearchError
|-- OptimisationError              a numerical optimiser that did not converge
`-- EstimationError                a fit with no valid answer (no mean reversion, a curve
                                   that cannot be fitted)
"""

from __future__ import annotations

from quant_research.errors import InvalidParameterError, QuantResearchError


class NotPositiveSemidefiniteError(InvalidParameterError):
    """A covariance matrix that is not symmetric positive semidefinite."""


class SingularCovarianceError(InvalidParameterError):
    """A covariance matrix that has to be inverted but is singular or nearly so."""


class OptimisationError(QuantResearchError):
    """A numerical optimiser stopped without meeting its convergence test."""


class EstimationError(QuantResearchError):
    """A statistical fit that has no valid answer on the data given."""
