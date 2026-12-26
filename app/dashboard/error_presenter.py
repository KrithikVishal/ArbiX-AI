"""Sanitized error presentation and logging for the dashboard (Milestone 8.1).

Never exposes raw exception details, arbitrary object representations, or
tracebacks to the UI or dashboard logs. Does not modify ``app/logging_config.py``.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from decimal import Decimal
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, field_serializer

from app.analytics.exceptions import AnalyticsDataError, PortfolioNotFoundError
from app.dashboard.config import DashboardConfigError

_SENSITIVE_KEY_MARKERS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "token",
    "private_key",
    "privatekey",
    "wallet",
    "authorization",
    "credential",
)

_ALLOWED_DETAIL_KEYS: frozenset[str] = frozenset(
    {
        "balance_keys",
        "reservation_keys",
        "order_ids",
        "fill_ids",
        "entry_ids",
        "fill_id",
        "seq_index",
        "period_start",
        "period_end",
        "filled_quantity",
        "fee_amount",
        "expected",
        "actual",
    }
)

# Explicit allow-lists for legitimate nested diagnostic mappings produced by
# AnalyticsService (FILL_ORDER_MISMATCH and RESERVATION_ORDER_MISMATCH).
_ALLOWED_ATTRIBUTION_KEYS: frozenset[str] = frozenset(
    {
        "order_id",
        "execution_id",
        "exchange_id",
        "symbol",
        "side",
        "currency",
    }
)

_ALLOWED_NESTED_KEYS_BY_PARENT: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "expected": _ALLOWED_ATTRIBUTION_KEYS,
        "actual": _ALLOWED_ATTRIBUTION_KEYS,
    }
)

_ERROR_MESSAGES: Mapping[str, str] = MappingProxyType(
    {
        "PORTFOLIO_NOT_FOUND": "The selected portfolio was not found in the database.",
        "DATABASE_NOT_FOUND": "No existing SQLite database file was found at the configured path.",
        "DATABASE_CONFIG_INVALID": "The configured SQLite database path or URL is invalid.",
        "DATABASE_MEMORY_UNSUPPORTED": "In-memory SQLite databases are not supported by the dashboard.",
        "DATABASE_READ_ONLY_INIT_FAILED": "Could not open the SQLite database safely in read-only mode.",
        "SQLITE_VERSION_UNSUPPORTED": "The installed SQLite version is too old for safe read-only WAL access.",
        "TRADING_MODE_INVALID": "Dashboard startup requires paper-trading mode.",
        "INVALID_PERIOD": "The requested time window start precedes or conflicts with the end boundary.",
        "NON_MONOTONIC_LEDGER_TIMESTAMPS": "Ledger timestamps are not monotonic relative to sequence order.",
        "INVALID_ENTRY_SEQUENCE": "Persisted ledger sequence integrity validation failed.",
        "INVALID_LEDGER_ENTRY": "A persisted ledger entry failed validation.",
        "INVALID_INITIAL_BALANCE": "An initial balance record failed validation.",
        "INITIAL_BALANCE_MISMATCH": "Initial balances do not match persisted initial_balance ledger entries.",
        "INVALID_BALANCE_RECORD": "A persisted balance record failed validation.",
        "RESERVATION_ORDER_MISMATCH": "A reservation event does not match its persisted order attribution.",
        "INVALID_RESERVATION_TRANSITION": "A reservation release transition is inconsistent with active state.",
        "RESERVATION_RECONCILIATION_FAILED": "Reconstructed reservations do not match persisted records.",
        "FILL_EXECUTION_MISMATCH": "A persisted fill references a missing or cross-portfolio execution.",
        "FILL_COVERAGE_MISMATCH": "Persisted fill coverage validation failed.",
        "FILL_ORDER_MISMATCH": "A persisted fill does not match its referenced order attribution.",
        "FILL_LEDGER_MISMATCH": "Persisted fill-linked ledger entries failed exact signature verification.",
        "INVALID_FILL": "A persisted fill record failed validation.",
        "INVALID_POSITION": "A persisted position record failed accounting consistency checks.",
        "INVALID_BALANCE_TRANSITION": "A ledger transition violated non-negative or balance equation invariants.",
        "BALANCE_RECONCILIATION_FAILED": "Reconstructed balances do not match persisted portfolio balances.",
        "DATABASE_ERROR": "The read-only database query could not be completed.",
    }
)

_GENERIC_MESSAGE = "An unexpected error occurred while loading read-only dashboard data."


def _is_sensitive_key(key: str) -> bool:
    low = key.strip().lower()
    return any(marker in low for marker in _SENSITIVE_KEY_MARKERS)


def _extract_error_code(message: str) -> str:
    if ":" in message:
        prefix = message.split(":", 1)[0].strip().upper()
        if prefix in _ERROR_MESSAGES:
            return prefix
    return "UNKNOWN_ERROR"


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
    allowed_keys: frozenset[str] | None = None,
) -> Any:
    """Recursively sanitize allow-listed diagnostic values without stringifying arbitrary objects.

    Any nested mapping without an explicit ``allowed_keys`` allow-list is
    dropped completely so unknown non-sensitive, filesystem, SQL, or debug keys
    can never leak into UI output or dashboard logs.
    """
    if depth > 4:
        return None
    vtype = type(value)
    if vtype in (str, int, bool, type(None)):
        return value
    if vtype is Decimal:
        return str(value) if value.is_finite() else None
    if vtype in (list, tuple, set, frozenset):
        out: list[Any] = []
        for item in value:
            san = _sanitize_value(item, depth=depth + 1, allowed_keys=allowed_keys)
            if san is not None or item is None:
                out.append(san)
        return out
    if isinstance(value, Mapping):
        if not allowed_keys:
            return None
        clean_map: dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str or k not in allowed_keys or _is_sensitive_key(k):
                continue
            nested_allowed = _ALLOWED_NESTED_KEYS_BY_PARENT.get(k)
            san = _sanitize_value(v, depth=depth + 1, allowed_keys=nested_allowed)
            if san is not None or v is None:
                clean_map[k] = san
        return clean_map
    # Drop unsupported/mutable/arbitrary objects without calling repr() or str().
    return None


def _sanitize_details(details: Mapping[str, Any] | None) -> MappingProxyType[str, Any]:
    if not details or not isinstance(details, Mapping):
        return MappingProxyType({})
    cleaned: dict[str, Any] = {}
    for key, val in details.items():
        if type(key) is not str or key not in _ALLOWED_DETAIL_KEYS or _is_sensitive_key(key):
            continue
        nested_allowed = _ALLOWED_NESTED_KEYS_BY_PARENT.get(key)
        san = _sanitize_value(val, allowed_keys=nested_allowed)
        if san is not None or val is None:
            cleaned[key] = san
    return MappingProxyType(cleaned)


class PresentedError(BaseModel):
    """Safe, immutable error representation for UI display and sanitized logging."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    error_code: str
    message: str
    sanitized_details: MappingProxyType[str, Any] = MappingProxyType({})

    @field_serializer("sanitized_details")
    def serialize_details(self, value: MappingProxyType[str, Any]) -> dict[str, Any]:
        return dict(value)


def present_error(
    exc: Exception,
    *,
    logger: logging.Logger | None = None,
) -> PresentedError:
    """Convert an exception into a sanitized ``PresentedError`` and optionally log it.

    Never passes raw ``exc.details`` or ``exc_info``/tracebacks to the logger or UI.
    """
    if isinstance(exc, PortfolioNotFoundError):
        code = "PORTFOLIO_NOT_FOUND"
        msg = _ERROR_MESSAGES[code]
        details: MappingProxyType[str, Any] = MappingProxyType({})
    elif isinstance(exc, AnalyticsDataError):
        code = _extract_error_code(str(exc))
        msg = _ERROR_MESSAGES.get(code, _GENERIC_MESSAGE)
        details = _sanitize_details(getattr(exc, "details", None))
    elif isinstance(exc, DashboardConfigError):
        code = _extract_error_code(str(exc))
        msg = _ERROR_MESSAGES.get(code, _GENERIC_MESSAGE)
        details = MappingProxyType({})
    elif isinstance(exc, sqlite3.Error):
        code = "DATABASE_ERROR"
        msg = _ERROR_MESSAGES[code]
        details = MappingProxyType({})
    else:
        code = "UNKNOWN_ERROR"
        msg = _GENERIC_MESSAGE
        details = MappingProxyType({})

    presented = PresentedError(
        error_code=code,
        message=msg,
        sanitized_details=details,
    )

    if logger is not None:
        # Log ONLY sanitized code & allow-listed plain dicts — no exc_info, no raw details.
        logger.error(
            "dashboard_error",
            extra={
                "error_code": presented.error_code,
                "error_details": dict(presented.sanitized_details),
            },
        )
    return presented
