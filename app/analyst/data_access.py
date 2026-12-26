"""Strict read-only analyst data-access facade (Milestones 9.1–9.2).

Reuses the shared UI-agnostic ``app.database.read_only_connection.ReadOnlyDatabaseConnection``
and delegates all financial calculations to ``app.analytics.service.AnalyticsService``.
Also provides a read-only reader for persisted ``executions.risk_assessment_json``
records (executed candidates only).

Important note on Python package imports:
    Importing ``app.database.read_only_connection`` executes ``app/database/__init__.py``,
    which eagerly imports persistence modules (including ``PersistenceService``) into
    ``sys.modules``. This module enforces a strict capability boundary: it never imports
    or invokes write-path symbols and exposes only read-only queries backed by
    ``mode=ro`` + ``PRAGMA query_only = ON``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.analyst.exceptions import AnalystConfigError, AnalystDataError
from app.analyst.models import ExecutedRiskAssessmentRecord
from app.analyst.scan_loader import parse_strict_json_decimal
from app.analytics.exceptions import AnalyticsDataError, PortfolioNotFoundError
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


def database_protected_paths(db_path: str | Path) -> tuple[Path, ...]:
    """Return resolved paths for the SQLite DB and its WAL/SHM/journal sidecars."""
    base = Path(db_path).expanduser().resolve(strict=False)
    return (
        base,
        Path(f"{base}-wal"),
        Path(f"{base}-shm"),
        Path(f"{base}-journal"),
    )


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

    @property
    def protected_paths(self) -> tuple[Path, ...]:
        return database_protected_paths(self._db.target)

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

    def get_executed_risk_assessments(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        section_read_sequence: int = 1,
    ) -> AnalystReadResult[tuple[ExecutedRiskAssessmentRecord, ...]]:
        """Read persisted ``executions.risk_assessment_json`` for executed candidates only.

        Filters optionally by ``executions.started_at`` UTC bounds and preserves
        canonical ``executions.rowid ASC`` ordering.
        """
        period_start, period_end = validate_utc_period(since, until)
        with self._db.read_transaction() as conn:
            exists = conn.execute(
                "SELECT 1 FROM portfolios WHERE portfolio_id = ?",
                (portfolio_id,),
            ).fetchone()
            if exists is None:
                raise PortfolioNotFoundError(
                    f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist."
                )
            rows = conn.execute(
                """
                SELECT execution_id, opportunity_id, status, outcome, started_at,
                       risk_assessment_json
                FROM executions
                WHERE portfolio_id = ?
                ORDER BY rowid ASC
                """,
                (portfolio_id,),
            ).fetchall()

        records: list[ExecutedRiskAssessmentRecord] = []
        for row in rows:
            try:
                started_at = _normalize_utc_timestamp(row["started_at"])
            except ValueError as exc:
                raise AnalystDataError(
                    f"INVALID_EXECUTION_TIMESTAMP: invalid started_at for execution '{row['execution_id']}'."
                ) from exc

            if period_start is not None and started_at < period_start:
                continue
            if period_end is not None and started_at > period_end:
                continue

            parsed = parse_strict_json_decimal(
                row["risk_assessment_json"],
                error_prefix="EXECUTED_RISK_JSON",
            )
            if not isinstance(parsed, dict):
                raise AnalystDataError(
                    f"EXECUTED_RISK_JSON_INVALID: risk_assessment_json for execution "
                    f"'{row['execution_id']}' must be a JSON object."
                )
            raw_reasons = parsed.get("rejection_reasons", ())
            if not isinstance(raw_reasons, list):
                raise AnalystDataError(
                    f"EXECUTED_RISK_JSON_INVALID: rejection_reasons for execution "
                    f"'{row['execution_id']}' must be a list."
                )
            try:
                record = ExecutedRiskAssessmentRecord(
                    execution_id=row["execution_id"],
                    opportunity_id=row["opportunity_id"],
                    status=row["status"],
                    outcome=row["outcome"],
                    started_at=started_at,
                    approved=parsed["approved"],
                    risk_status=parsed["risk_status"],
                    evaluated_notional=parsed["evaluated_notional"],
                    evaluated_net_profit=parsed["evaluated_net_profit"],
                    evaluated_net_return_percent=parsed["evaluated_net_return_percent"],
                    currency=parsed["currency"],
                    evaluation_timestamp=parsed["evaluation_timestamp"],
                    rejection_reasons=tuple(str(r)[:512] for r in raw_reasons[:64]),
                )
            except (KeyError, ValidationError, ValueError, TypeError) as exc:
                raise AnalystDataError(
                    f"EXECUTED_RISK_JSON_INVALID: failed to validate risk_assessment_json "
                    f"for execution '{row['execution_id']}'."
                ) from exc
            records.append(record)

        return AnalystReadResult(
            report=tuple(records),
            retrieved_at_utc=datetime.now(timezone.utc),
            section_read_sequence=section_read_sequence,
        )
