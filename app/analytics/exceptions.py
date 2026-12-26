"""Explicit exception hierarchy for the ArbiX AI analytics layer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
from types import MappingProxyType
from typing import Any


def _freeze_value(value: Any) -> Any:
    """Recursively convert mutable containers into immutable equivalents."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, (str, bytes)):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, Sequence):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, AbstractSet):
        return frozenset(_freeze_value(item) for item in value)
    return value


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
        self.details: MappingProxyType[str, Any] = (
            _freeze_value(details) if details is not None else MappingProxyType({})
        )
