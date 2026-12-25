"""Explicit exception hierarchy for the ArbiX AI paper-trading engine."""

from __future__ import annotations


class PaperTradingError(Exception):
    """Base exception for all paper-trading architecture and validation errors."""


class PaperTradingDisabledError(PaperTradingError):
    """Raised when attempting to initialize or use paper trading while disabled."""


class RiskApprovalRequiredError(PaperTradingError):
    """Raised when an execution engine is initialized without valid risk approval."""


class InvalidExecutionRequestError(PaperTradingError):
    """Raised when an execution request or configuration argument is malformed."""


class ExecutionValidationError(PaperTradingError):
    """Raised when execution records fail validation or status consistency checks."""
