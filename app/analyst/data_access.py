"""Strict read-only analyst data-access facade (Milestone 9.1).

Reuses the shared UI-agnostic ``app.database.read_only_connection.ReadOnlyDatabaseConnection``
and delegates all financial calculations to ``app.analytics.service.AnalyticsService``.

Important note on Python package imports:
    Importing ``app.database.read_only_connection`` executes ``app/database/__init__.py``,
    which eagerly imports persistence modules (including ``PersistenceService``) into
    ``sys.modules``. This module enforces a strict capability boundary: it never imports
    or invokes write-path symbols and exposes only read-only ``AnalyticsService`` calls
    backed by ``mode=ro`` + ``PRAGMA query_only = ON``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from app.analyst.exceptions import AnalystConfigError
from app.analytics.exceptions import AnalyticsDataError
from app.analytics.models import (
    ExecutionPerformanceReport,
    HistoricalBalanceReport,
    PortfolioAnalyticsSnapshot,
    PortfolioProfitabilityReport,
)
from app.analytics.service import AnalyticsService
from app.data.models import _normalize_utc_timestamp
from app.database.read_only_connection import (
    ReadOnlyDatabaseConnection,
    ReadOnlyDatabaseError,
)

T = TypeVar("T")


def validate_utc_period(
    since: datetime | None,
    until: datetime | None,
) -> tuple[datetime | None, datetime | None]:
    """Normalize optional UTC period bounds and reject ``since > until``."""
    try:
        period_start = _normalize_utc_timestamp(since) if since is not None else None
        period_end = _normalize_utc_timestamp(until) if until is not None else None
    except ValueError as exc:
        raise AnalyticsDataError(f"INVALID_PERIOD: {exc}") from exc

    if period_start is not None and period_end is not None and period_start > period_end:
        raise AnalyticsDataError(
            f"INVALID_PERIOD: period_start ({period_start.isoformat()}) "
            f"exceeds period_end ({period_end.isoformat()}).",
            details={
                "period_start": period_start.isoformat(),
                "period_end": period_end.isoformat(),
            },
        )
    return period_start, period_end


class AnalystReadResult(BaseModel, Generic[T]):
    """Immutable wrapper pairing an analytics result with its retrieval provenance.

    ``retrieved_at_utc`` is the UTC timestamp when the retrieval completed — NOT
    a database snapshot commit timestamp.
    ``section_read_sequence`` is a 1-based ordinal assigned within a bundle — NOT
    a SQLite transaction ID.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    report: T
    retrieved_at_utc: datetime
    section_read_sequence: int = Field(..., ge=1)


class AnalystDataAccess:
    """Uncached read-only adapter over ``AnalyticsService`` for external AI analysis."""

    def __init__(self, db_path: str | Path) -> None:
        try:
            self._db = ReadOnlyDatabaseConnection(db_path)
        except ReadOnlyDatabaseError as exc:
            raise AnalystConfigError(str(exc)) from exc
        self._analytics = AnalyticsService(self._db)  # type: ignore[arg-type]

    @property
    def database_path(self) -> str:
        return self._db.target

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "AnalystDataAccess":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def list_portfolio_ids(self) -> list[str]:
        """Return persisted portfolio IDs using a fresh read-only query."""
        return self._analytics.list_portfolio_ids()

    def get_portfolio_summary(
        self,
        portfolio_id: str,
        *,
        section_read_sequence: int = 1,
    ) -> AnalystReadResult[PortfolioAnalyticsSnapshot]:
        """Retrieve a fresh uncached ``PortfolioAnalyticsSnapshot``."""
        snapshot = self._analytics.get_portfolio_analytics(portfolio_id)
        return AnalystReadResult(
            report=snapshot,
            retrieved_at_utc=datetime.now(timezone.utc),
            section_read_sequence=section_read_sequence,
        )

    def get_profitability_report(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        section_read_sequence: int = 1,
    ) -> AnalystReadResult[PortfolioProfitabilityReport]:
        """Retrieve a fresh uncached ``PortfolioProfitabilityReport``."""
        period_start, period_end = validate_utc_period(since, until)
        report = self._analytics.get_portfolio_profitability_report(
            portfolio_id,
            since=period_start,
            until=period_end,
        )
        return AnalystReadResult(
            report=report,
            retrieved_at_utc=datetime.now(timezone.utc),
            section_read_sequence=section_read_sequence,
        )

    def get_execution_performance(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        section_read_sequence: int = 1,
    ) -> AnalystReadResult[ExecutionPerformanceReport]:
        """Retrieve a fresh uncached ``ExecutionPerformanceReport``."""
        period_start, period_end = validate_utc_period(since, until)
        report = self._analytics.get_execution_performance_report(
            portfolio_id,
            since=period_start,
            until=period_end,
        )
        return AnalystReadResult(
            report=report,
            retrieved_at_utc=datetime.now(timezone.utc),
            section_read_sequence=section_read_sequence,
        )

    def get_historical_balance_report(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        include_snapshots: bool = False,
        section_read_sequence: int = 1,
    ) -> AnalystReadResult[HistoricalBalanceReport]:
        """Retrieve a fresh uncached ``HistoricalBalanceReport``."""
        period_start, period_end = validate_utc_period(since, until)
        report = self._analytics.get_historical_balance_report(
            portfolio_id,
            since=period_start,
            until=period_end,
            include_snapshots=include_snapshots,
        )
        return AnalystReadResult(
            report=report,
            retrieved_at_utc=datetime.now(timezone.utc),
            section_read_sequence=section_read_sequence,
        )
