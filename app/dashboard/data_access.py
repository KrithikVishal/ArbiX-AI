"""Strict read-only SQLite adapter and thin analytics facade (Milestone 8.1 / 9.1).

Delegates SQLite read-only connection management to the shared
``app.database.read_only_connection`` module and translates
``ReadOnlyDatabaseError`` into ``DashboardConfigError`` for backward
compatibility with existing dashboard callers and tests.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict

from app.analytics.models import (
    ExecutionPerformanceReport,
    PortfolioAnalyticsSnapshot,
    PortfolioProfitabilityReport,
)
from app.analytics.service import AnalyticsService
from app.dashboard.config import DashboardConfigError
from app.dashboard.periods import validate_utc_period
from app.database.read_only_connection import (
    ReadOnlyDatabaseConnection as _SharedReadOnlyDatabaseConnection,
)
from app.database.read_only_connection import (
    ReadOnlyDatabaseError,
)
from app.database.read_only_connection import (
    check_sqlite_wal_ro_support as _shared_check_sqlite_wal_ro_support,
)

T = TypeVar("T")


def check_sqlite_wal_ro_support(version_str: str | None = None) -> tuple[int, int, int]:
    """Verify runtime SQLite supports read-only WAL access (>= 3.22.0)."""
    try:
        return _shared_check_sqlite_wal_ro_support(version_str)
    except ReadOnlyDatabaseError as exc:
        raise DashboardConfigError(str(exc)) from exc


class ReadOnlyDatabaseConnection(_SharedReadOnlyDatabaseConnection):
    """Dashboard compatibility wrapper over shared ``ReadOnlyDatabaseConnection``.

    Preserves ``DashboardConfigError`` semantics without duplicating SQLite logic.
    Intentionally omits any ``transaction()`` write method.
    """

    def __init__(self, db_path: str | Path) -> None:
        try:
            super().__init__(db_path)
        except ReadOnlyDatabaseError as exc:
            raise DashboardConfigError(str(exc)) from exc

    def connect(self) -> sqlite3.Connection:
        try:
            return super().connect()
        except ReadOnlyDatabaseError as exc:
            raise DashboardConfigError(str(exc)) from exc



class RetrievedReport(BaseModel, Generic[T]):
    """Immutable wrapper pairing an analytics result with its UTC retrieval time.

    ``retrieved_at_utc`` reflects when the dashboard retrieved the report from
    SQLite — NOT an exact database snapshot commit timestamp.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    report: T
    retrieved_at_utc: datetime


class DashboardDataAccess:
    """Thin uncached read-only adapter over ``AnalyticsService`` for Portfolio Overview."""

    def __init__(self, db_path: str | Path) -> None:
        self._db = ReadOnlyDatabaseConnection(db_path)
        self._analytics = AnalyticsService(self._db)  # type: ignore[arg-type]

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "DashboardDataAccess":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def list_portfolio_ids(self) -> list[str]:
        """Return persisted portfolio IDs using a fresh read-only query."""
        return self._analytics.list_portfolio_ids()

    def get_portfolio_overview(
        self,
        portfolio_id: str,
    ) -> RetrievedReport[PortfolioAnalyticsSnapshot]:
        """Retrieve a fresh uncached ``PortfolioAnalyticsSnapshot``."""
        snapshot = self._analytics.get_portfolio_analytics(portfolio_id)
        return RetrievedReport(
            report=snapshot,
            retrieved_at_utc=datetime.now(timezone.utc),
        )

    def get_profitability_report(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> RetrievedReport[PortfolioProfitabilityReport]:
        """Retrieve a fresh uncached ``PortfolioProfitabilityReport``.

        Validates ``since <= until`` defensively BEFORE calling ``AnalyticsService``.
        """
        period_start, period_end = validate_utc_period(since, until)
        report = self._analytics.get_portfolio_profitability_report(
            portfolio_id,
            since=period_start,
            until=period_end,
        )
        return RetrievedReport(
            report=report,
            retrieved_at_utc=datetime.now(timezone.utc),
        )

    def get_execution_performance(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> RetrievedReport[ExecutionPerformanceReport]:
        """Retrieve a fresh uncached ``ExecutionPerformanceReport``.

        Validates ``since <= until`` defensively BEFORE calling ``AnalyticsService``.
        """
        period_start, period_end = validate_utc_period(since, until)
        report = self._analytics.get_execution_performance_report(
            portfolio_id,
            since=period_start,
            until=period_end,
        )
        return RetrievedReport(
            report=report,
            retrieved_at_utc=datetime.now(timezone.utc),
        )
