"""Immutable Pydantic v2 models for the ArbiX AI external analyst core (Milestone 9.1).

Design guarantees:
- Wraps existing ``app.analytics.models`` outputs directly without duplicating
  financial accounting, profitability, fee, or P&L calculations.
- All monetary, quantity, fee, and P&L fields remain exact finite ``Decimal`` values.
- Unrelated currencies are never summed into a single total.
- Quantities are never summed across different trading symbols.
- Every section records its retrieval-completion UTC timestamp and a 1-based
  ``section_read_sequence`` ordinal within the report bundle (NOT a SQLite
  transaction ID or snapshot commit ID).
- Multi-section bundles retrieved via independent ``AnalyticsService`` read calls
  must carry ``is_atomic_snapshot=False`` and a non-empty warning.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator

from app.analytics.models import (
    ExecutionPerformanceReport,
    HistoricalBalanceReport,
    PortfolioAnalyticsSnapshot,
    PortfolioProfitabilityReport,
    PositionProfitabilitySummary,
    SideFeeBreakdown,
    UntrackedInventorySummary,
)
from app.data.models import _normalize_utc_timestamp

ANALYST_REPORT_SCHEMA_VERSION = "1.0.0"

INDEPENDENT_TX_WARNING = (
    "Report sections were retrieved via independent SQLite read transactions and do not "
    "represent a single atomic database snapshot. If the paper-trading engine committed "
    "writes during report generation, totals or counts across sections may reflect "
    "different commit points."
)

SectionName = Literal[
    "summary",
    "profitability",
    "fees",
    "execution",
    "positions",
    "history",
]

DataAvailabilityStatus = Literal["available", "partial", "unavailable"]


class SectionProvenance(BaseModel):
    """Per-section provenance within one generated analyst report bundle.

    ``retrieved_at_utc`` is the UTC timestamp when the retrieval call completed,
    NOT a database snapshot commit timestamp.
    ``section_read_sequence`` is a 1-based ordinal assigned within one report
    bundle (NOT a SQLite transaction ID).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    section_name: SectionName
    source: Literal["sqlite_analytics_service", "unavailable"]
    retrieved_at_utc: datetime | None = None
    section_read_sequence: int | None = Field(default=None, ge=1)
    available: bool
    unavailable_reason: str | None = None
    period_since_utc: datetime | None = None
    period_until_utc: datetime | None = None

    @field_validator("retrieved_at_utc", "period_since_utc", "period_until_utc", mode="before")
    @classmethod
    def validate_optional_utc(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _normalize_utc_timestamp(value)

    @model_validator(mode="after")
    def validate_availability_fields(self) -> "SectionProvenance":
        if self.available:
            if self.retrieved_at_utc is None or self.section_read_sequence is None:
                raise ValueError(
                    "Available sections must include retrieved_at_utc and section_read_sequence."
                )
        else:
            if not self.unavailable_reason:
                raise ValueError("Unavailable sections must specify unavailable_reason.")
        return self


class SnapshotConsistencyMetadata(BaseModel):
    """Explicit indicator of whether bundle sections share one atomic DB snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["single_transaction", "independent_read_transactions"]
    is_atomic_snapshot: bool
    distinct_read_transactions: int = Field(..., ge=0)
    warning: str | None = None

    @model_validator(mode="after")
    def validate_consistency_invariants(self) -> "SnapshotConsistencyMetadata":
        if self.mode == "independent_read_transactions" and self.is_atomic_snapshot:
            raise ValueError(
                "is_atomic_snapshot must be False when mode is 'independent_read_transactions'."
            )
        if not self.is_atomic_snapshot and not (self.warning and self.warning.strip()):
            raise ValueError(
                "A non-empty warning is required whenever is_atomic_snapshot is False."
            )
        return self


class AnalystReportMetadata(BaseModel):
    """Top-level provenance, consistency, and trust-boundary metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_schema_version: str = Field(default=ANALYST_REPORT_SCHEMA_VERSION, min_length=1)
    generated_at_utc: datetime
    portfolio_id: str = Field(..., min_length=1)
    trading_mode: Literal["paper"] = "paper"
    database_path: str = Field(..., min_length=1)
    snapshot_consistency: SnapshotConsistencyMetadata
    sections: tuple[SectionProvenance, ...] = ()
    known_limitations: tuple[str, ...] = ()
    trust_boundary: Literal["untrusted_external_data"] = "untrusted_external_data"

    @field_validator("generated_at_utc", mode="before")
    @classmethod
    def validate_generated_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class AnalystSummarySection(BaseModel):
    """Portfolio summary section reusing ``PortfolioAnalyticsSnapshot`` verbatim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_status: DataAvailabilityStatus
    snapshot: PortfolioAnalyticsSnapshot
    unrealized_pnl_available: bool = False
    unrealized_pnl_status: Literal["unavailable"] = "unavailable"
    unrealized_pnl_note: str


class AnalystProfitabilitySection(BaseModel):
    """Profitability section reusing ``PortfolioProfitabilityReport`` verbatim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_status: DataAvailabilityStatus
    report: PortfolioProfitabilityReport
    period_filter_semantics: str
    unrealized_pnl_available: bool = False
    unrealized_pnl_status: Literal["unavailable"] = "unavailable"


class AnalystFeesSection(BaseModel):
    """Per-currency fee section projected directly from ``PortfolioProfitabilityReport``.

    Contains no recalculated totals and never combines different currencies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    data_status: DataAvailabilityStatus
    period_start: datetime | None = None
    period_end: datetime | None = None
    period_filter_semantics: str
    fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    buy_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    sell_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    by_side_fees: tuple[SideFeeBreakdown, ...] = ()
    exchange_fees: MappingProxyType[str, MappingProxyType[str, Decimal]] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    symbol_fees: MappingProxyType[str, MappingProxyType[str, Decimal]] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_validator("period_start", "period_end", mode="before")
    @classmethod
    def validate_period_utc(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _normalize_utc_timestamp(value)

    @field_serializer("fees_by_currency", "buy_fees_by_currency", "sell_fees_by_currency")
    def serialize_currency_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)

    @field_serializer("exchange_fees", "symbol_fees")
    def serialize_nested_currency_maps(
        self,
        value: MappingProxyType[str, MappingProxyType[str, Decimal]],
    ) -> dict[str, dict[str, Decimal]]:
        return {outer_k: dict(inner) for outer_k, inner in value.items()}


class AnalystExecutionSection(BaseModel):
    """Execution performance section reusing ``ExecutionPerformanceReport`` verbatim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_status: DataAvailabilityStatus
    report: ExecutionPerformanceReport
    period_filter_semantics: str


class AnalystPositionsSection(BaseModel):
    """Positions and untracked-inventory section (never aggregates across symbols)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_status: DataAvailabilityStatus
    positions: tuple[PositionProfitabilitySummary, ...] = ()
    untracked_inventory: tuple[UntrackedInventorySummary, ...] = ()
    tracked_inventory_position_count: int = Field(default=0, ge=0)
    untracked_only_position_count: int = Field(default=0, ge=0)
    unrealized_pnl_available: bool = False
    unrealized_pnl_status: Literal["unavailable"] = "unavailable"
    unrealized_pnl_note: str


class AnalystHistorySection(BaseModel):
    """Historical balance and movement section reusing ``HistoricalBalanceReport`` verbatim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_status: DataAvailabilityStatus
    report: HistoricalBalanceReport
    period_filter_semantics: str


class AnalystReportBundle(BaseModel):
    """Immutable top-level Milestone 9.1 analyst core report bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: AnalystReportMetadata
    summary: AnalystSummarySection | None = None
    profitability: AnalystProfitabilitySection | None = None
    fees: AnalystFeesSection | None = None
    execution: AnalystExecutionSection | None = None
    positions: AnalystPositionsSection | None = None
    history: AnalystHistorySection | None = None
