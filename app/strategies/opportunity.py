"""Typed Pydantic v2 models for triangular arbitrage evaluation results.

Tracks:
- Explicit CCXT-compatible precision modes (``decimal_places`` vs ``tick_size``).
- Exact requested vs executed input/notional amounts and residual balances.
- Distinct statuses for mathematical profitability, market-constraint
  verification, and overall execution eligibility.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.strategies.cycle_finder import ConversionDirection

ConstraintCheckStatus = Literal["passed", "failed", "unavailable"]
ExecutionEligibility = Literal["eligible", "unverified", "rejected"]
PrecisionMode = Literal["decimal_places", "tick_size"]
ValuationStatus = Literal["complete", "partial", "unavailable"]
CapitalAvailabilityStatus = Literal["available", "insufficient", "unverified"]
DataFreshnessStatus = Literal["fresh", "stale", "future", "invalid", "skewed"]

_SUPPORTED_PRECISION_MODES = frozenset({"decimal_places", "tick_size"})


def _validate_precision_pair(
    value: Decimal | int | None,
    mode: str | None,
    field_name: str,
) -> None:
    if value is None:
        if mode is not None and mode not in _SUPPORTED_PRECISION_MODES:
            raise ValueError(
                f"Unsupported {field_name}_mode '{mode}'. "
                f"Supported modes: {sorted(_SUPPORTED_PRECISION_MODES)}."
            )
        return

    if mode is None:
        raise ValueError(
            f"{field_name}_mode must be specified when {field_name} is provided "
            "(use 'decimal_places' or 'tick_size')."
        )
    if mode not in _SUPPORTED_PRECISION_MODES:
        raise ValueError(
            f"Unsupported {field_name}_mode '{mode}'. "
            f"Supported modes: {sorted(_SUPPORTED_PRECISION_MODES)}."
        )

    if mode == "decimal_places":
        if isinstance(value, bool):
            raise ValueError(f"{field_name} cannot be a boolean.")
        dec = Decimal(str(value))
        if not dec.is_finite() or dec < Decimal("0") or dec != dec.to_integral_value():
            raise ValueError(
                f"{field_name} with mode 'decimal_places' must be a non-negative integer, got {value!r}."
            )
    elif mode == "tick_size":
        if isinstance(value, bool):
            raise ValueError(f"{field_name} cannot be a boolean.")
        dec = Decimal(str(value))
        if not dec.is_finite() or dec <= Decimal("0"):
            raise ValueError(
                f"{field_name} with mode 'tick_size' must be a positive finite Decimal, got {value!r}."
            )


class MarketConstraints(BaseModel):
    """Optional exchange market trading rules for a single trading pair.

    Do not invent missing values: leave unknown fields as ``None`` so the
    engine explicitly reports constraints as ``unavailable`` when absent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_amount: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        description="Minimum executable base-asset quantity.",
    )
    min_cost: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        description="Minimum executable quote-asset notional cost.",
    )
    amount_precision: Decimal | int | None = Field(
        default=None,
        description="Amount precision interpreted according to amount_precision_mode.",
    )
    amount_precision_mode: str | None = Field(
        default=None,
        description="Explicit precision mode: 'decimal_places' or 'tick_size'.",
    )
    price_precision: Decimal | int | None = Field(
        default=None,
        description="Price precision interpreted according to price_precision_mode.",
    )
    price_precision_mode: str | None = Field(
        default=None,
        description="Explicit precision mode: 'decimal_places' or 'tick_size'.",
    )

    @model_validator(mode="after")
    def validate_precision_metadata(self) -> "MarketConstraints":
        _validate_precision_pair(
            self.amount_precision, self.amount_precision_mode, "amount_precision"
        )
        _validate_precision_pair(
            self.price_precision, self.price_precision_mode, "price_precision"
        )
        return self

    @property
    def has_any_constraint(self) -> bool:
        return any(
            v is not None
            for v in (
                self.min_amount,
                self.min_cost,
                self.amount_precision,
                self.price_precision,
            )
        )

    @property
    def has_complete_constraints(self) -> bool:
        """Return True only when all execution-verification rules are supplied."""
        return (
            self.min_amount is not None
            and self.min_cost is not None
            and self.amount_precision is not None
            and self.amount_precision_mode in _SUPPORTED_PRECISION_MODES
        )


class ResidualBalance(BaseModel):
    """Unspent asset quantity retained after precision rounding or partial execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset: str
    amount: Decimal = Field(..., ge=Decimal("0"))


class ConversionLegResult(BaseModel):
    """Detailed execution breakdown for a single order-book conversion leg."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    direction: ConversionDirection
    input_asset: str
    output_asset: str
    input_amount: Decimal = Field(
        ...,
        description="Actual input asset amount executed (equals executed_input_amount).",
    )
    requested_input_amount: Decimal = Field(
        ...,
        description="Input amount requested before precision rounding.",
    )
    executed_input_amount: Decimal = Field(
        ...,
        description="Actual input amount consumed on the order book after rounding.",
    )
    residual_input_amount: Decimal = Field(
        ...,
        ge=Decimal("0"),
        description="Unspent input asset retained after rounding.",
    )
    requested_notional: Decimal = Field(
        ...,
        description="Requested quote-asset notional before rounding.",
    )
    executed_notional: Decimal = Field(
        ...,
        description="Actual quote-asset notional executed on the order book.",
    )
    gross_output_before_rounding: Decimal = Field(
        ...,
        description="Raw gross output obtained before amount precision rounding.",
    )
    gross_output_amount: Decimal = Field(
        ...,
        description="Gross output after amount precision rounding (before taker fee).",
    )
    fee_rate: Decimal
    fee_amount: Decimal
    fee_asset: str
    net_output_amount: Decimal
    effective_price: Decimal = Field(
        ...,
        description="Volume-weighted execution price expressed as QUOTE per BASE.",
    )
    levels_consumed: int = Field(..., ge=1)
    base_liquidity_consumed: Decimal
    quote_liquidity_consumed: Decimal
    order_book_timestamp: datetime
    constraints_status: ConstraintCheckStatus = "unavailable"


class TriangularOpportunity(BaseModel):
    """Complete evaluation record for a single triangular arbitrage cycle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange: str
    cycle: tuple[str, str, str]
    path: str
    start_asset: str
    initial_investment: Decimal
    final_balance: Decimal | None = None
    total_portfolio_value: Decimal | None = Field(
        default=None,
        description=(
            "Estimated end-of-cycle portfolio value in start_asset including "
            "any residual start_asset and conservatively valued intermediate residuals."
        ),
    )
    residual_balances: tuple[ResidualBalance, ...] = Field(default_factory=tuple)
    unvalued_residuals: tuple[ResidualBalance, ...] = Field(default_factory=tuple)
    residual_valuation_status: ValuationStatus = Field(
        default="unavailable",
        description="Status of depth-aware residual valuation: complete, partial, or unavailable.",
    )
    gross_profit: Decimal | None = None
    total_fees: Decimal | None = None
    net_profit: Decimal | None = None
    net_return_percent: Decimal | None = None
    legs: tuple[ConversionLegResult, ...] = Field(default_factory=tuple)
    market_data_timestamps: tuple[datetime, ...] = Field(default_factory=tuple)
    detection_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    is_mathematically_profitable: bool = False
    is_profitable: bool = False
    constraints_status: ConstraintCheckStatus = "unavailable"
    execution_eligibility: ExecutionEligibility = "rejected"
    rejection_reasons: tuple[str, ...] = Field(default_factory=tuple)


class CrossExchangeOpportunity(BaseModel):
    """Complete evaluation record for a single two-exchange spot arbitrage direction.

    Assumes pre-funded inventory on both exchanges:
    - Quote currency must already be available on ``buy_exchange``.
    - Base currency must already be available on ``sell_exchange``.
    No automatic transfers, blockchain delays, or withdrawals are assumed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    base_currency: str
    quote_currency: str
    buy_exchange: str
    sell_exchange: str
    requested_quote_amount: Decimal
    buy_avg_price: Decimal | None = None
    sell_avg_price: Decimal | None = None
    gross_base_quantity: Decimal | None = None
    net_base_quantity: Decimal | None = None
    sell_base_quantity: Decimal | None = None
    quote_amount_spent: Decimal | None = None
    gross_quote_proceeds: Decimal | None = None
    net_quote_proceeds: Decimal | None = None
    buy_fee: Decimal | None = None
    buy_fee_asset: str | None = None
    sell_fee: Decimal | None = None
    sell_fee_asset: str | None = None
    buy_fee_rate: Decimal | None = None
    sell_fee_rate: Decimal | None = None
    buy_fee_quote_equivalent: Decimal | None = Field(
        default=None,
        description="Buy fee converted to quote_currency using effective buy_avg_price (buy_fee * buy_avg_price).",
    )
    total_fees_quote: Decimal | None = Field(
        default=None,
        description="Actual total fees in quote_currency: buy_fee_quote_equivalent + sell_fee.",
    )
    gross_to_net_execution_delta_quote: Decimal | None = Field(
        default=None,
        description=(
            "Difference between zero-fee reference profit and fee-inclusive net profit "
            "(gross_profit - net_profit); includes both fees and depth/quantity effects."
        ),
    )
    residual_quote_on_buy_exchange: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    residual_base_on_buy_exchange: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    gross_profit: Decimal | None = Field(
        default=None,
        description="Zero-fee reference profit in quote_currency (independent ledger).",
    )
    net_profit: Decimal | None = None
    net_return_percent: Decimal | None = None
    required_quote_balance: Decimal | None = Field(
        default=None,
        description="Pre-funded quote balance required on buy_exchange.",
    )
    required_base_balance: Decimal | None = Field(
        default=None,
        description="Pre-funded base balance required on sell_exchange.",
    )
    buy_levels_consumed: int = Field(default=0, ge=0)
    sell_levels_consumed: int = Field(default=0, ge=0)
    order_book_timestamps: tuple[datetime, ...] = Field(default_factory=tuple)
    detection_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    data_freshness_status: DataFreshnessStatus = "invalid"
    constraints_status: ConstraintCheckStatus = "unavailable"
    capital_availability_status: CapitalAvailabilityStatus = "unverified"
    is_mathematically_profitable: bool = False
    execution_eligibility: ExecutionEligibility = "rejected"
    rejection_reasons: tuple[str, ...] = Field(default_factory=tuple)
