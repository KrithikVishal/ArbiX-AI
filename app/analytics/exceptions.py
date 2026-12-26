"""Explicit exception hierarchy for the ArbiX AI analytics layer."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any


class AnalyticsError(Exception):
    """Base exception for read-only analytics and reporting errors."""


class PortfolioNotFoundError(AnalyticsError):
    """Raised when analytics queries target a portfolio that does not exist."""


class AnalyticsDataError(AnalyticsError):
    """Raised when persisted analytical records are missing required fields or invalid."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.details: MappingProxyType[str, Any] = MappingProxyType(
            dict(details) if details is not None else {}
        )
