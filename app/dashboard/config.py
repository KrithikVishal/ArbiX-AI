"""Validated, read-only dashboard configuration (Milestone 8.1).

Reuses ``get_settings()`` and ``resolve_sqlite_path()`` without duplicating
SQLite URL parsing or opening writable database connections.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import get_settings
from app.database.connection import PersistenceError, resolve_sqlite_path


class DashboardConfigError(Exception):
    """Raised when dashboard configuration is invalid or unsafe."""


class DashboardConfig(BaseModel):
    """Immutable configuration for the read-only ArbiX AI dashboard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    app_name: str = Field(..., min_length=1)
    trading_mode: Literal["paper"] = Field(default="paper")
    db_path: Path
    bind_host: str = Field(default="127.0.0.1")


def load_dashboard_config(
    *,
    database_target: str | Path | None = None,
    bind_host: str = "127.0.0.1",
) -> DashboardConfig:
    """Resolve and validate dashboard settings without creating or opening the DB."""
    settings = get_settings()
    if settings.TRADING_MODE != "paper":
        raise DashboardConfigError(
            f"TRADING_MODE_INVALID: dashboard requires 'paper' mode, got '{settings.TRADING_MODE}'."
        )

    raw_target = database_target if database_target is not None else settings.DATABASE_URL
    try:
        resolved_str = resolve_sqlite_path(raw_target)
    except PersistenceError as exc:
        raise DashboardConfigError(f"DATABASE_CONFIG_INVALID: {exc}") from exc

    if resolved_str == ":memory:":
        raise DashboardConfigError(
            "DATABASE_MEMORY_UNSUPPORTED: dashboard cannot attach read-only to an in-memory SQLite database."
        )

    db_path = Path(resolved_str)
    if not db_path.exists() or not db_path.is_file():
        raise DashboardConfigError(
            f"DATABASE_NOT_FOUND: SQLite database file does not exist at '{db_path}'. "
            "The dashboard will never create missing directories or database files."
        )

    return DashboardConfig(
        app_name=settings.APP_NAME,
        trading_mode="paper",
        db_path=db_path.resolve(),
        bind_host=bind_host,
    )
