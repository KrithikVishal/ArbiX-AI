"""Explicit exception hierarchy for the ArbiX AI analytics layer."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from types import MappingProxyType
from typing import Any

_ALLOWED_KEY_TYPES: tuple[type[Any], ...] = (str, bytes, int, float, bool, Decimal)
_ALLOWED_SCALAR_TYPES: tuple[type[Any], ...] = (str, bytes, int, float, bool, Decimal, type(None))


def _freeze_key(key: Any) -> Any:
    """Allow only explicitly supported immutable scalar mapping keys."""
    if type(key) in _ALLOWED_KEY_TYPES:
        return key
    raise TypeError(
        f"Unsupported diagnostic mapping key type: {type(key).__name__}. "
        f"Allowed key types: str, bytes, int, float, bool, Decimal."
    )


def _freeze_value(value: Any) -> Any:
    """Recursively convert supported containers into immutable equivalents.

    Uses exact type checks for scalars and containers so mutable subclasses or
    arbitrary custom objects cannot bypass immutability validation.
    """
    if isinstance(value, Mapping):
        return MappingProxyType({_freeze_key(k): _freeze_value(v) for k, v in value.items()})
    val_type = type(value)
    if val_type in _ALLOWED_SCALAR_TYPES:
        return value
    if val_type is bytearray:
        return bytes(value)
    if val_type in (list, tuple):
        return tuple(_freeze_value(item) for item in value)
    if val_type in (set, frozenset):
        return frozenset(_freeze_value(item) for item in value)
    raise TypeError(
        f"Unsupported diagnostic value type: {val_type.__name__}. "
        f"Allowed types: Mapping, list, tuple, set, frozenset, bytearray, "
        f"str, bytes, int, float, bool, Decimal, None."
    )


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
        if details is None:
            self.details: MappingProxyType[str, Any] = MappingProxyType({})
        elif not isinstance(details, Mapping):
            raise TypeError(
                f"AnalyticsDataError details must be a mapping or None, got {type(details).__name__}."
            )
        else:
            self.details = _freeze_value(details)
