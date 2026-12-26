"""Explicit exception hierarchy for the ArbiX AI external analyst core (Milestone 9.1)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from app.analytics.exceptions import _freeze_value


class AnalystError(Exception):
    """Base error for read-only analyst operations."""


class AnalystConfigError(AnalystError):
    """Raised when analyst configuration or database attachment is invalid."""


class AnalystOutputError(AnalystError):
    """Raised when writing an analyst report output file is unsafe or fails."""


class AnalystDataError(AnalystError):
    """Raised when analytical data required for an analyst report is invalid."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if details is None:
            self.details: MappingProxyType[str, Any] = MappingProxyType({})
        elif not isinstance(details, Mapping):
            raise TypeError(
                f"AnalystDataError details must be a mapping or None, got {type(details).__name__}."
            )
        else:
            self.details = _freeze_value(details)
