"""Strict read-only SQLite adapter and thin analytics facade (Milestone 8.1).

Enforces SQLite URI ``mode=ro`` + ``PRAGMA query_only = ON``. Never creates
missing databases/directories, never runs WAL/synchronous pragmas, never uses
``immutable=1``, and never exposes write-capable transaction APIs.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generic, Iterator, TypeVar

from pydantic import BaseModel, ConfigDict

from app.analytics.models import (
    ExecutionPerformanceReport,
    PortfolioAnalyticsSnapshot,
    PortfolioProfitabilityReport,
)
from app.analytics.service import AnalyticsService
from app.dashboard.config import DashboardConfigError
from app.dashboard.periods import validate_utc_period

_MIN_WAL_RO_SQLITE_VERSION: tuple[int, int, int] = (3, 22, 0)

T = TypeVar("T")


def _parse_sqlite_version(version_str: str) -> tuple[int, int, int]:
    parts = version_str.strip().split(".")
    nums: list[int] = []
    for part in parts[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def check_sqlite_wal_ro_support(version_str: str | None = None) -> tuple[int, int, int]:
    """Verify runtime SQLite supports read-only WAL access (>= 3.22.0)."""
    raw = version_str if version_str is not None else sqlite3.sqlite_version
    parsed = _parse_sqlite_version(raw)
    if parsed < _MIN_WAL_RO_SQLITE_VERSION:
        raise DashboardConfigError(
            f"SQLITE_VERSION_UNSUPPORTED: SQLite {raw} is below the minimum "
            "3.22.0 required for safe read-only WAL database access."
        )
    return parsed


class ReadOnlyDatabaseConnection:
    """Read-only SQLite connection wrapper compatible with ``AnalyticsService``.

    Intentionally omits any ``transaction()`` write method.
    """

    def __init__(self, db_path: str | Path) -> None:
        check_sqlite_wal_ro_support()
        raw_str = str(db_path).strip()
        if not raw_str:
            raise DashboardConfigError("DATABASE_CONFIG_INVALID: database path cannot be empty.")
        if raw_str == ":memory:":
            raise DashboardConfigError(
                "DATABASE_MEMORY_UNSUPPORTED: read-only dashboard connection rejects ':memory:'."
            )
        path = Path(raw_str)
        if not path.exists() or not path.is_file():
            raise DashboardConfigError(
                f"DATABASE_NOT_FOUND: SQLite database file does not exist at '{path}'."
            )
        self._path = path.resolve()
        self._conn: sqlite3.Connection | None = None

    @property
    def target(self) -> str:
        return str(self._path)

    @property
    def is_open(self) -> bool:
        return self._conn is not None

    def connect(self) -> sqlite3.Connection:
        """Open (or return existing) read-only URI SQLite connection."""
        if self._conn is not None:
            return self._conn
        if not self._path.exists() or not self._path.is_file():
            raise DashboardConfigError(
                f"DATABASE_NOT_FOUND: SQLite database file does not exist at '{self._path}'."
            )
        uri = f"{self._path.as_uri()}?mode=ro"
        conn = sqlite3.connect(
            uri,
            uri=True,
            isolation_level=None,
            detect_types=0,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = ON;")
            conn.execute("PRAGMA foreign_keys = ON;")
        except sqlite3.Error as exc:
            conn.close()
            raise DashboardConfigError(
                f"DATABASE_READ_ONLY_INIT_FAILED: cannot open '{self._path}' safely in read-only mode."
            ) from exc
        self._conn = conn
        return conn

    def close(self) -> None:
        """Close the underlying read-only SQLite connection cleanly."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "ReadOnlyDatabaseConnection":
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @contextmanager
    def read_transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute reads inside a deferred SQLite snapshot without write access."""
        conn = self.connect()
        conn.execute("BEGIN;")
        try:
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
            raise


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
