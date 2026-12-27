"""Exceptions for the forecast ledger and scoring (Pillar 12).

They hang off the framework's family in ``quant_research.errors`` so callers can catch either
the specific case or the broad one:

    LedgerError (QuantResearchError)
    |-- LedgerIntegrityError (DataIntegrityError)   the file was edited, reordered or cut
    |-- SealedForecastError                          a sealed forecast touched before it opens
    |-- DuplicateForecastError (ResearchInputError)  a forecast id that is already logged
    `-- ResolutionError (ResearchInputError)         an outcome that cannot settle a forecast
        `-- PendingResolution                        an input is not published yet
    InvalidForecastError (InvalidParameterError)     a forecast payload or score input that is
                                                     out of range (probability above 1, ...)
"""

from __future__ import annotations

from quant_research.errors import (
    DataIntegrityError,
    InvalidParameterError,
    QuantResearchError,
    ResearchInputError,
)


class LedgerError(QuantResearchError):
    """Base class for every ledger problem."""


class LedgerIntegrityError(LedgerError, DataIntegrityError):
    """The ledger file does not verify: a record was edited, removed, reordered or cut short."""


class SealedForecastError(LedgerError):
    """A sealed forecast was resolved or scored before its registered opening date."""


class DuplicateForecastError(LedgerError, ResearchInputError):
    """A forecast id that is already in the ledger."""


class ResolutionError(LedgerError, ResearchInputError):
    """An outcome that cannot settle the forecast it names (unknown id, too early, no data)."""


class InvalidForecastError(InvalidParameterError):
    """A forecast or score input outside its valid range."""


class PendingResolution(ResolutionError):
    """An input of the outcome is not published yet; try again after the next refresh."""
