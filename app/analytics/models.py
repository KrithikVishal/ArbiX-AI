"""Immutable Pydantic v2 result models for ArbiX AI analytics (Milestone 7.0).

Financial correctness guarantees:
- All monetary, quantity, fee, and P&L values use exact finite ``Decimal``.
- Unrelated currencies are never combined into a single financial total.
- Mapping fields use ``MappingProxyType`` for deep immutability with plain
  ``dict`` serializers for Python and JSON output.
- All timestamps are timezone-aware and normalized to UTC.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from app.data.models import _normalize_utc_timestamp
from app.risk.policy import _to_finite_decimal


class ExecutionCounts(BaseModel):
    """Aggregate execution counts broken down by terminal and active status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_executions: int = Field(default=0, ge=0)
    completed_executions: int = Field(default=0, ge=0)
    partially_executed_executions: int = Field(default=0, ge=0)
    failed_executions: int = Field(default=0, ge=0)
    cancelled_executions: int = Field(default=0, ge=0)
    pending_executions: int = Field(default=0, ge=0)
    executions_with_residual_exposure: int = Field(default=0, ge=0)


class ExecutionTimingRecord(BaseModel):
    """Timestamp and duration record for a single persisted execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_id: str
    opportunity_id: str
    status: str
    outcome: str
    has_residual_exposure: bool
    started_at: datetime
    completed_at: datetime | None = None
    duration_seconds: Decimal | None = None

    @field_validator("started_at", mode="before")
    @classmethod
    def validate_started_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)

    @field_validator("completed_at", mode="before")
    @classmethod
    def validate_completed_at(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _normalize_utc_timestamp(value)


class QuantityBreakdown(BaseModel):
    """Requested vs. filled base quantity per symbol (never mixes symbols)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    base_currency: str
    quote_currency: str
    order_count: int = Field(default=0, ge=0)
    fill_count: int = Field(default=0, ge=0)
    requested_quantity: Decimal = Field(default=Decimal("0"))
    filled_quantity: Decimal = Field(default=Decimal("0"))
    unfilled_quantity: Decimal = Field(default=Decimal("0"))
    fill_ratio: Decimal | None = None

    @field_validator("requested_quantity", "filled_quantity", "unfilled_quantity", mode="before")
    @classmethod
    def validate_qty(cls, value: object, info: object) -> Decimal:
        return _to_finite_decimal(value, getattr(info, "field_name", "quantity"))


class ExchangeAnalyticsBreakdown(BaseModel):
    """Per-exchange read-only order, fill, quantity, and fee breakdown."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    exchange_id: str
    order_count: int = Field(default=0, ge=0)
    fill_count: int = Field(default=0, ge=0)
    symbols: tuple[str, ...] = ()
    requested_quantity_by_symbol: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    filled_quantity_by_symbol: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    buy_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    sell_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_serializer(
        "requested_quantity_by_symbol",
        "filled_quantity_by_symbol",
        "fees_by_currency",
        "buy_fees_by_currency",
        "sell_fees_by_currency",
    )
    def serialize_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)


class SymbolAnalyticsBreakdown(BaseModel):
    """Per-symbol read-only order, fill, quantity, notional, and fee breakdown."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    symbol: str
    base_currency: str
    quote_currency: str
    exchanges: tuple[str, ...] = ()
    order_count: int = Field(default=0, ge=0)
    fill_count: int = Field(default=0, ge=0)
    requested_quantity: Decimal = Field(default=Decimal("0"))
    filled_quantity: Decimal = Field(default=Decimal("0"))
    unfilled_quantity: Decimal = Field(default=Decimal("0"))
    fill_ratio: Decimal | None = None
    executed_notional_quote: Decimal = Field(default=Decimal("0"))
    fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    buy_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    sell_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_serializer(
        "fees_by_currency",
        "buy_fees_by_currency",
        "sell_fees_by_currency",
    )
    def serialize_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)


class HistoricalBalanceRecord(BaseModel):
    """Persisted portfolio balance record for a single ``(exchange_id, currency)``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    currency: str
    total: Decimal
    available: Decimal
    reserved: Decimal
    updated_at: datetime

    @field_validator("updated_at", mode="before")
    @classmethod
    def validate_updated_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class HistoricalPositionRecord(BaseModel):
    """Persisted position record preserving tracked vs. untracked inventory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    symbol: str
    base_currency: str
    quote_currency: str
    quantity: Decimal
    average_entry_price: Decimal
    cost_basis: Decimal
    gross_quantity_acquired: Decimal
    total_buy_fees_base: Decimal
    total_buy_fees_quote_equivalent: Decimal
    untracked_sold_quantity: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal | None = None
    updated_at: datetime

    @field_validator("updated_at", mode="before")
    @classmethod
    def validate_updated_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class HistoricalLedgerEntryRecord(BaseModel):
    """Persisted immutable ledger entry record returned by read-only queries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entry_id: str
    seq_index: int = Field(..., ge=0)
    execution_id: str | None = None
    order_id: str | None = None
    fill_id: str | None = None
    exchange_id: str
    currency: str
    entry_type: str
    amount: Decimal
    timestamp: datetime
    description: str = ""

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class PortfolioAnalyticsSnapshot(BaseModel):
    """Top-level read-only analytical summary for a persisted portfolio."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    portfolio_id: str
    schema_version: int = Field(..., ge=0)
    execution_counts: ExecutionCounts
    total_orders: int = Field(default=0, ge=0)
    total_fills: int = Field(default=0, ge=0)
    execution_timings: tuple[ExecutionTimingRecord, ...] = ()
    exchange_breakdowns: tuple[ExchangeAnalyticsBreakdown, ...] = ()
    symbol_breakdowns: tuple[SymbolAnalyticsBreakdown, ...] = ()
    quantity_breakdowns: tuple[QuantityBreakdown, ...] = ()
    initial_balances: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    current_balances: tuple[HistoricalBalanceRecord, ...] = ()
    positions: tuple[HistoricalPositionRecord, ...] = ()
    realized_pnl_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    buy_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    sell_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    ledger_entry_count: int = Field(default=0, ge=0)
    data_limitations: tuple[str, ...] = ()

    @field_serializer(
        "initial_balances",
        "realized_pnl_by_currency",
        "fees_by_currency",
        "buy_fees_by_currency",
        "sell_fees_by_currency",
    )
    def serialize_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)
