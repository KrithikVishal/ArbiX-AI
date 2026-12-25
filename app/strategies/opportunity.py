"""Typed Pydantic v2 models for triangular arbitrage evaluation results."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.strategies.cycle_finder import ConversionDirection

ConstraintCheckStatus = Literal["passed", "failed", "unavailable"]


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
    amount_precision: int | None = Field(
        default=None,
        ge=0,
        description="Number of decimal places allowed for base-asset amount.",
    )
    price_precision: int | None = Field(
        default=None,
        ge=0,
        description="Number of decimal places allowed for price.",
    )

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


class ConversionLegResult(BaseModel):
    """Detailed execution breakdown for a single order-book conversion leg."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    direction: ConversionDirection
    input_asset: str
    output_asset: str
    input_amount: Decimal
    gross_output_amount: Decimal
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
    gross_profit: Decimal | None = None
    total_fees: Decimal | None = None
    net_profit: Decimal | None = None
    net_return_percent: Decimal | None = None
    legs: tuple[ConversionLegResult, ...] = Field(default_factory=tuple)
    market_data_timestamps: tuple[datetime, ...] = Field(default_factory=tuple)
    detection_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    is_profitable: bool = False
    constraints_status: ConstraintCheckStatus = "unavailable"
    rejection_reasons: tuple[str, ...] = Field(default_factory=tuple)
