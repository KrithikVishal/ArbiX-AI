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


class ExecutionRates(BaseModel):
    """Execution lifecycle rates with explicit denominators.

    Rate definitions:
        - ``completion_rate = completed_executions / total_executions``
        - ``partial_execution_rate = partially_executed_executions / total_executions``
        - ``failure_rate = failed_executions / total_executions``
        - ``cancellation_rate = cancelled_executions / total_executions``
        - ``residual_exposure_rate = executions_with_residual_exposure / total_executions``
        - ``terminal_completion_rate = completed_executions / terminal_executions``
          where ``terminal_executions = completed + failed + cancelled``.
        All rates are ``None`` when their denominator is zero.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_executions: int = Field(default=0, ge=0)
    terminal_executions: int = Field(default=0, ge=0)
    pending_executions: int = Field(default=0, ge=0)
    completed_executions: int = Field(default=0, ge=0)
    partially_executed_executions: int = Field(default=0, ge=0)
    failed_executions: int = Field(default=0, ge=0)
    cancelled_executions: int = Field(default=0, ge=0)
    executions_with_residual_exposure: int = Field(default=0, ge=0)
    completion_rate: Decimal | None = None
    partial_execution_rate: Decimal | None = None
    failure_rate: Decimal | None = None
    cancellation_rate: Decimal | None = None
    residual_exposure_rate: Decimal | None = None
    terminal_completion_rate: Decimal | None = None


class DurationStatistics(BaseModel):
    """Exact Decimal execution duration statistics (excludes missing durations)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_count: int = Field(default=0, ge=0)
    excluded_count: int = Field(default=0, ge=0)
    average_seconds: Decimal | None = None
    median_seconds: Decimal | None = None
    min_seconds: Decimal | None = None
    max_seconds: Decimal | None = None
    p90_seconds: Decimal | None = None
    p95_seconds: Decimal | None = None


class FillRatioDistribution(BaseModel):
    """Distribution of per-order fill ratios across standard buckets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    zero: int = Field(default=0, ge=0)
    gt_0_to_25: int = Field(default=0, ge=0)
    gt_25_to_50: int = Field(default=0, ge=0)
    gt_50_to_75: int = Field(default=0, ge=0)
    gt_75_lt_100: int = Field(default=0, ge=0)
    full_100: int = Field(default=0, ge=0)
    invalid_or_unavailable: int = Field(default=0, ge=0)


class OrderPerformanceMetric(BaseModel):
    """Per-order execution performance metrics (exact Decimal)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_id: str
    execution_id: str
    exchange_id: str
    symbol: str
    side: str
    status: str
    requested_quantity: Decimal
    filled_quantity: Decimal
    unfilled_quantity: Decimal
    fill_ratio: Decimal | None = None


class ExecutionLegMetric(BaseModel):
    """Per-leg fill metric preserving exchange, symbol, and side attribution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_id: str
    exchange_id: str
    symbol: str
    side: str
    status: str
    requested_quantity: Decimal
    filled_quantity: Decimal
    unfilled_quantity: Decimal
    fill_ratio: Decimal | None = None


class MultiLegExecutionQuality(BaseModel):
    """Multi-leg execution quality evaluation (never sums across different symbols)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_id: str
    opportunity_id: str
    status: str
    outcome: str
    legs_available: bool
    leg_count: int = Field(default=0, ge=0)
    filled_leg_count: int = Field(default=0, ge=0)
    partially_filled_leg_count: int = Field(default=0, ge=0)
    unfilled_leg_count: int = Field(default=0, ge=0)
    all_legs_filled: bool | None = None
    has_mixed_leg_fills: bool | None = None
    least_filled_leg: ExecutionLegMetric | None = None
    legs: tuple[ExecutionLegMetric, ...] = ()


class SideOrderPerformance(BaseModel):
    """Per-side order performance (never aggregates quantities across symbols)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    side: str
    order_count: int = Field(default=0, ge=0)
    fill_count: int = Field(default=0, ge=0)
    fully_filled_orders: int = Field(default=0, ge=0)
    partially_filled_orders: int = Field(default=0, ge=0)
    unfilled_orders: int = Field(default=0, ge=0)
    average_fill_ratio: Decimal | None = None


class ExchangeOrderPerformance(BaseModel):
    """Per-exchange order performance summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    order_count: int = Field(default=0, ge=0)
    fill_count: int = Field(default=0, ge=0)
    fully_filled_orders: int = Field(default=0, ge=0)
    partially_filled_orders: int = Field(default=0, ge=0)
    unfilled_orders: int = Field(default=0, ge=0)
    average_fill_ratio: Decimal | None = None


class SymbolOrderPerformance(BaseModel):
    """Per-symbol order performance summary (single-symbol quantities only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    order_count: int = Field(default=0, ge=0)
    fill_count: int = Field(default=0, ge=0)
    fully_filled_orders: int = Field(default=0, ge=0)
    partially_filled_orders: int = Field(default=0, ge=0)
    unfilled_orders: int = Field(default=0, ge=0)
    requested_quantity: Decimal = Field(default=Decimal("0"))
    filled_quantity: Decimal = Field(default=Decimal("0"))
    unfilled_quantity: Decimal = Field(default=Decimal("0"))
    average_fill_ratio: Decimal | None = None


class ExecutionPerformanceReport(BaseModel):
    """Top-level immutable Milestone 7.1 execution performance analytics report."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    portfolio_id: str
    period_start: datetime | None = None
    period_end: datetime | None = None
    rates: ExecutionRates
    duration_statistics: DurationStatistics
    total_orders: int = Field(default=0, ge=0)
    total_fills: int = Field(default=0, ge=0)
    fully_filled_orders: int = Field(default=0, ge=0)
    partially_filled_orders: int = Field(default=0, ge=0)
    unfilled_orders: int = Field(default=0, ge=0)
    average_fill_ratio: Decimal | None = None
    fill_ratio_distribution: FillRatioDistribution
    order_metrics: tuple[OrderPerformanceMetric, ...] = ()
    multi_leg_quality: tuple[MultiLegExecutionQuality, ...] = ()
    by_exchange: tuple[ExchangeOrderPerformance, ...] = ()
    by_symbol: tuple[SymbolOrderPerformance, ...] = ()
    by_side: tuple[SideOrderPerformance, ...] = ()
    by_status: MappingProxyType[str, int] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    by_outcome: MappingProxyType[str, int] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_serializer("by_status", "by_outcome")
    def serialize_count_maps(self, value: MappingProxyType[str, int]) -> dict[str, int]:
        return dict(value)


class PositionProfitabilitySummary(BaseModel):
    """Per-position profitability summary reusing persisted ``PortfolioLedger`` values.

    ``realized_pnl`` is denominated in ``quote_currency`` and already incorporates
    buy-side base fees (via net-quantity average cost) and sell-side quote fees
    (via net proceeds). Untracked sales are excluded from ``realized_pnl``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    symbol: str
    base_currency: str
    quote_currency: str
    quantity: Decimal
    gross_quantity_acquired: Decimal
    average_entry_price: Decimal
    cost_basis: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal | None = None
    unrealized_pnl_available: bool = False
    total_buy_fees_base: Decimal
    total_buy_fees_quote_equivalent: Decimal
    untracked_sold_quantity: Decimal
    has_tracked_inventory: bool
    has_untracked_sales: bool
    updated_at: datetime

    @field_validator("updated_at", mode="before")
    @classmethod
    def validate_updated_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class UntrackedInventorySummary(BaseModel):
    """Summary of sold quantity exceeding tracked spot inventory (excluded from realized P&L)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    symbol: str
    base_currency: str
    quote_currency: str
    untracked_sold_quantity: Decimal
    has_tracked_inventory: bool
    remaining_tracked_quantity: Decimal
    updated_at: datetime

    @field_validator("updated_at", mode="before")
    @classmethod
    def validate_updated_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class ExchangeProfitabilityBreakdown(BaseModel):
    """Per-exchange realized P&L and fee breakdown strictly grouped by currency."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    exchange_id: str
    position_count: int = Field(default=0, ge=0)
    fill_count: int = Field(default=0, ge=0)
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

    @field_serializer(
        "realized_pnl_by_currency",
        "fees_by_currency",
        "buy_fees_by_currency",
        "sell_fees_by_currency",
    )
    def serialize_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)


class SymbolProfitabilityBreakdown(BaseModel):
    """Per-symbol realized P&L and fee breakdown strictly grouped by currency."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    symbol: str
    base_currency: str
    quote_currency: str
    exchanges: tuple[str, ...] = ()
    position_count: int = Field(default=0, ge=0)
    fill_count: int = Field(default=0, ge=0)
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

    @field_serializer(
        "realized_pnl_by_currency",
        "fees_by_currency",
        "buy_fees_by_currency",
        "sell_fees_by_currency",
    )
    def serialize_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)


class SideFeeBreakdown(BaseModel):
    """Per-side (buy/sell) trading fee breakdown strictly grouped by currency."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    side: str
    fill_count: int = Field(default=0, ge=0)
    fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_serializer("fees_by_currency")
    def serialize_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)


class PortfolioProfitabilityReport(BaseModel):
    """Top-level immutable Milestone 7.2 portfolio profitability and P&L report."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    portfolio_id: str
    schema_version: int = Field(..., ge=0)
    period_start: datetime | None = None
    period_end: datetime | None = None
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
    positive_pnl_position_count: int = Field(default=0, ge=0)
    negative_pnl_position_count: int = Field(default=0, ge=0)
    zero_pnl_position_count: int = Field(default=0, ge=0)
    tracked_inventory_position_count: int = Field(default=0, ge=0)
    untracked_only_position_count: int = Field(default=0, ge=0)
    positions: tuple[PositionProfitabilitySummary, ...] = ()
    untracked_inventory: tuple[UntrackedInventorySummary, ...] = ()
    by_exchange: tuple[ExchangeProfitabilityBreakdown, ...] = ()
    by_symbol: tuple[SymbolProfitabilityBreakdown, ...] = ()
    by_side_fees: tuple[SideFeeBreakdown, ...] = ()
    unrealized_pnl_available: bool = False
    unrealized_pnl_note: str = ""
    accounting_conventions: tuple[str, ...] = ()
    data_limitations: tuple[str, ...] = ()

    @field_serializer(
        "realized_pnl_by_currency",
        "fees_by_currency",
        "buy_fees_by_currency",
        "sell_fees_by_currency",
    )
    def serialize_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)


class BalanceSnapshotPoint(BaseModel):
    """Single ledger-entry balance transition for one ``(exchange_id, currency)`` pair."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq_index: int = Field(..., ge=0)
    entry_id: str
    timestamp: datetime
    exchange_id: str
    currency: str
    entry_type: str
    entry_amount: Decimal
    delta_total: Decimal
    delta_available: Decimal
    delta_reserved: Decimal
    total_after: Decimal
    available_after: Decimal
    reserved_after: Decimal
    is_trade_balance_movement: bool
    is_reservation_movement: bool
    execution_id: str | None = None
    order_id: str | None = None
    fill_id: str | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class CurrencyBalanceMovementSummary(BaseModel):
    """Per-currency balance movement summary (never mixes currencies).

    Represents per-currency balance movements (including base-asset inventory
    movements such as BTC/ETH as well as quote currencies). Does NOT represent
    profit, fiat cash flow, or portfolio equity.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    initial_allocation: Decimal = Field(default=Decimal("0"))
    initial_allocations_in_period: Decimal = Field(default=Decimal("0"))
    opening_total: Decimal = Field(default=Decimal("0"))
    opening_available: Decimal = Field(default=Decimal("0"))
    opening_reserved: Decimal = Field(default=Decimal("0"))
    closing_total: Decimal = Field(default=Decimal("0"))
    closing_available: Decimal = Field(default=Decimal("0"))
    closing_reserved: Decimal = Field(default=Decimal("0"))
    trade_credits: Decimal = Field(default=Decimal("0"))
    trade_debits: Decimal = Field(default=Decimal("0"))
    fees: Decimal = Field(default=Decimal("0"))
    net_trade_balance_movement: Decimal = Field(default=Decimal("0"))
    net_balance_change: Decimal = Field(default=Decimal("0"))
    total_reserved_delta: Decimal = Field(default=Decimal("0"))
    total_released_delta: Decimal = Field(default=Decimal("0"))
    realized_pnl_memo: Decimal = Field(default=Decimal("0"))
    trade_movement_event_count: int = Field(default=0, ge=0)
    reservation_event_count: int = Field(default=0, ge=0)


class ExchangeBalanceHistory(BaseModel):
    """Historical balance movement summary and optional snapshots for ``(exchange_id, currency)``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    currency: str
    initial_allocation: Decimal = Field(default=Decimal("0"))
    movement_summary: CurrencyBalanceMovementSummary
    snapshots: tuple[BalanceSnapshotPoint, ...] = ()


class ReservationReconciliationEntry(BaseModel):
    """Order-level reservation reconciliation record for ``(exchange_id, currency, order_id)``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_id: str
    exchange_id: str
    currency: str
    reconstructed_amount: Decimal
    persisted_amount: Decimal
    diff: Decimal
    matched: bool


class BalanceReconciliationEntry(BaseModel):
    """Full-history reconciliation record for ``(exchange_id, currency)``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    currency: str
    reconstructed_total: Decimal
    reconstructed_available: Decimal
    reconstructed_reserved: Decimal
    persisted_total: Decimal
    persisted_available: Decimal
    persisted_reserved: Decimal
    total_diff: Decimal
    available_diff: Decimal
    reserved_diff: Decimal
    matched: bool


class HistoricalBalanceReconciliationReport(BaseModel):
    """Full-history reconciliation summary (all flags True on every returned report)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reconciled: bool
    initial_balances_matched: bool
    entry_seq_matched: bool
    reservations_matched: bool
    fill_ledger_matched: bool
    realized_pnl_adjustments_matched: bool
    checked_pairs: int = Field(default=0, ge=0)
    mismatched_pairs: int = Field(default=0, ge=0)
    entries: tuple[BalanceReconciliationEntry, ...] = ()
    reservation_entries: tuple[ReservationReconciliationEntry, ...] = ()
    issues: tuple[str, ...] = ()


class HistoricalBalanceReport(BaseModel):
    """Top-level immutable Milestone 7.3 historical balance and movement analytics report."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    portfolio_id: str
    schema_version: int = Field(..., ge=0)
    period_start: datetime | None = None
    period_end: datetime | None = None
    entry_seq: int = Field(..., ge=0)
    total_ledger_entries_replayed: int = Field(..., ge=0)
    period_ledger_entries: int = Field(..., ge=0)
    timestamps_monotonic: bool
    initial_allocations_by_exchange_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    initial_allocations_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    movements_by_currency: tuple[CurrencyBalanceMovementSummary, ...] = ()
    exchange_histories: tuple[ExchangeBalanceHistory, ...] = ()
    reconciliation: HistoricalBalanceReconciliationReport
    data_limitations: tuple[str, ...] = ()

    @field_serializer(
        "initial_allocations_by_exchange_currency",
        "initial_allocations_by_currency",
    )
    def serialize_alloc_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)


