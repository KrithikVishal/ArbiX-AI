"""Immutable Pydantic v2 execution models for ArbiX AI paper trading.

All monetary values use finite ``Decimal`` arithmetic and all timestamps are
validated as timezone-aware datetimes normalized to UTC. These models record
paper-trading artifacts only; they never represent real exchange orders.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.data.models import _normalize_utc_timestamp
from app.risk.models import RiskAssessment
from app.risk.policy import _to_finite_decimal

OrderSide = Literal["buy", "sell"]
OrderType = Literal["market"]
OrderStatus = Literal["pending", "partially_filled", "filled", "rejected", "cancelled"]
ExecutionStatus = Literal[
    "pending",
    "partially_executed",
    "completed",
    "failed",
    "cancelled",
]


def _validate_non_empty_id(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty.")
    return cleaned


def _validate_currency_decimal_map(
    raw: object,
    field_name: str,
) -> dict[str, Decimal]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_name} must be a mapping of currency to non-negative Decimal.")
    result: dict[str, Decimal] = {}
    for raw_currency, raw_amount in raw.items():
        if not isinstance(raw_currency, str):
            raise ValueError(f"{field_name} currency key must be a string, got {raw_currency!r}.")
        currency = raw_currency.strip().upper()
        if not currency:
            raise ValueError(f"{field_name} currency key cannot be empty.")
        if currency in result:
            raise ValueError(
                f"{field_name} contains duplicate currency key after normalization: '{currency}'."
            )
        amount = _to_finite_decimal(raw_amount, f"{field_name}[{currency}]")
        if amount < Decimal("0"):
            raise ValueError(
                f"{field_name}[{currency}] cannot be negative, got {amount}."
            )
        result[currency] = amount
    return result


class PaperOrder(BaseModel):
    """Immutable representation of a single simulated paper-trading order."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    order_id: str = Field(..., min_length=1, max_length=128)
    opportunity_id: str = Field(..., min_length=1, max_length=128)
    exchange_id: str = Field(..., min_length=1, max_length=64)
    symbol: str = Field(..., min_length=3, max_length=64)
    side: OrderSide
    order_type: OrderType = "market"
    requested_quantity: Decimal = Field(
        ...,
        description="Requested order quantity (strictly positive finite Decimal).",
    )
    status: OrderStatus = "pending"
    created_at: datetime = Field(..., description="Timezone-aware UTC creation timestamp.")
    updated_at: datetime = Field(..., description="Timezone-aware UTC last-update timestamp.")

    @field_validator("order_id", "opportunity_id")
    @classmethod
    def validate_ids(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "id")
        return _validate_non_empty_id(value, field_name)

    @field_validator("exchange_id")
    @classmethod
    def normalize_exchange_id(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("exchange_id cannot be empty.")
        return cleaned

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if "/" not in normalized:
            raise ValueError(
                f"symbol '{value}' must be in BASE/QUOTE format (e.g., BTC/USDT)."
            )
        base, quote = normalized.split("/", 1)
        if not base or not quote:
            raise ValueError(
                f"symbol '{value}' must contain non-empty BASE and QUOTE assets."
            )
        return normalized

    @field_validator("requested_quantity", mode="before")
    @classmethod
    def validate_requested_quantity(cls, value: object) -> Decimal:
        dec = _to_finite_decimal(value, "requested_quantity")
        if dec <= Decimal("0"):
            raise ValueError(f"requested_quantity must be > 0, got {dec}.")
        return dec

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def validate_timestamps(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)

    @model_validator(mode="after")
    def validate_timestamp_order(self) -> "PaperOrder":
        if self.updated_at < self.created_at:
            raise ValueError(
                f"updated_at ({self.updated_at.isoformat()}) cannot be earlier than "
                f"created_at ({self.created_at.isoformat()})."
            )
        return self


class PaperFill(BaseModel):
    """Immutable fill record produced by a simulated paper-trading execution."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    fill_id: str = Field(..., min_length=1, max_length=128)
    order_id: str = Field(..., min_length=1, max_length=128)
    exchange_id: str = Field(..., min_length=1, max_length=64)
    symbol: str = Field(..., min_length=3, max_length=64)
    side: OrderSide
    filled_quantity: Decimal = Field(
        ...,
        description="Filled base quantity (strictly positive finite Decimal).",
    )
    fill_price: Decimal = Field(
        ...,
        description="Execution price per unit (strictly positive finite Decimal).",
    )
    fee_amount: Decimal = Field(
        ...,
        description="Fee charged for this fill (finite Decimal >= 0).",
    )
    fee_currency: str = Field(..., min_length=1, max_length=16)
    filled_at: datetime = Field(..., description="Timezone-aware UTC fill timestamp.")

    @field_validator("fill_id", "order_id")
    @classmethod
    def validate_ids(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "id")
        return _validate_non_empty_id(value, field_name)

    @field_validator("exchange_id")
    @classmethod
    def normalize_exchange_id(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("exchange_id cannot be empty.")
        return cleaned

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if "/" not in normalized:
            raise ValueError(
                f"symbol '{value}' must be in BASE/QUOTE format (e.g., BTC/USDT)."
            )
        base, quote = normalized.split("/", 1)
        if not base or not quote:
            raise ValueError(
                f"symbol '{value}' must contain non-empty BASE and QUOTE assets."
            )
        return normalized

    @field_validator("fee_currency")
    @classmethod
    def normalize_fee_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("fee_currency cannot be empty.")
        return normalized

    @field_validator("filled_quantity", "fill_price", mode="before")
    @classmethod
    def validate_positive_decimal(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "value")
        dec = _to_finite_decimal(value, field_name)
        if dec <= Decimal("0"):
            raise ValueError(f"{field_name} must be > 0, got {dec}.")
        return dec

    @field_validator("fee_amount", mode="before")
    @classmethod
    def validate_fee_amount(cls, value: object) -> Decimal:
        dec = _to_finite_decimal(value, "fee_amount")
        if dec < Decimal("0"):
            raise ValueError(f"fee_amount cannot be negative, got {dec}.")
        return dec

    @field_validator("filled_at", mode="before")
    @classmethod
    def validate_filled_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class PaperExecution(BaseModel):
    """Immutable aggregate record of a paper-trading execution attempt.

    Retains the originating ``RiskAssessment`` alongside orders, fills, status,
    timestamps, and any failure reasons.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    execution_id: str = Field(..., min_length=1, max_length=128)
    opportunity_id: str = Field(..., min_length=1, max_length=128)
    risk_assessment: RiskAssessment
    orders: tuple[PaperOrder, ...] = Field(default_factory=tuple)
    fills: tuple[PaperFill, ...] = Field(default_factory=tuple)
    status: ExecutionStatus = "pending"
    started_at: datetime = Field(..., description="Timezone-aware UTC start timestamp.")
    completed_at: datetime | None = Field(
        default=None,
        description="Timezone-aware UTC completion timestamp, if finished.",
    )
    failure_reasons: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("execution_id", "opportunity_id")
    @classmethod
    def validate_ids(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "id")
        return _validate_non_empty_id(value, field_name)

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

    @model_validator(mode="after")
    def validate_execution_consistency(self) -> "PaperExecution":
        if self.completed_at is not None and self.completed_at < self.started_at:
            raise ValueError(
                f"completed_at ({self.completed_at.isoformat()}) cannot be earlier than "
                f"started_at ({self.started_at.isoformat()})."
            )

        order_ids: set[str] = set()
        for order in self.orders:
            if order.order_id in order_ids:
                raise ValueError(f"Duplicate order_id '{order.order_id}' in execution.")
            if order.opportunity_id != self.opportunity_id:
                raise ValueError(
                    f"Order '{order.order_id}' opportunity_id '{order.opportunity_id}' "
                    f"does not match execution opportunity_id '{self.opportunity_id}'."
                )
            order_ids.add(order.order_id)

        fill_ids: set[str] = set()
        for fill in self.fills:
            if fill.fill_id in fill_ids:
                raise ValueError(f"Duplicate fill_id '{fill.fill_id}' in execution.")
            if fill.order_id not in order_ids:
                raise ValueError(
                    f"Fill '{fill.fill_id}' references unknown order_id '{fill.order_id}'."
                )
            fill_ids.add(fill.fill_id)

        if self.status == "completed":
            if self.completed_at is None:
                raise ValueError("completed execution must set completed_at.")
            if not self.orders:
                raise ValueError("completed execution must contain at least one order.")
            if not self.fills:
                raise ValueError("completed execution must contain at least one fill.")
            if self.failure_reasons:
                raise ValueError("completed execution cannot contain failure_reasons.")
        elif self.status == "partially_executed":
            if not self.orders:
                raise ValueError("partially_executed execution must contain at least one order.")
            if not self.fills:
                raise ValueError("partially_executed execution must contain at least one fill.")
        elif self.status == "failed":
            if not self.failure_reasons:
                raise ValueError("failed execution must include at least one failure reason.")
        elif self.status == "pending":
            if self.completed_at is not None:
                raise ValueError("pending execution cannot set completed_at.")

        return self


class ExecutionSummary(BaseModel):
    """Immutable aggregate summary across one or more paper executions."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    execution_count: int = Field(..., ge=0)
    completed_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    partially_executed_count: int = Field(..., ge=0)
    total_filled_quantity: Decimal = Field(default=Decimal("0"))
    total_fees_by_currency: dict[str, Decimal] = Field(default_factory=dict)
    total_notional_by_quote_currency: dict[str, Decimal] = Field(default_factory=dict)

    @field_validator(
        "execution_count",
        "completed_count",
        "failed_count",
        "partially_executed_count",
        mode="before",
    )
    @classmethod
    def reject_bool_counts(cls, value: object, info: object) -> object:
        field_name = getattr(info, "field_name", "count")
        if isinstance(value, bool):
            raise ValueError(f"{field_name} must be an integer, not bool.")
        return value

    @field_validator("total_filled_quantity", mode="before")
    @classmethod
    def validate_total_filled_quantity(cls, value: object) -> Decimal:
        dec = _to_finite_decimal(value, "total_filled_quantity")
        if dec < Decimal("0"):
            raise ValueError(f"total_filled_quantity cannot be negative, got {dec}.")
        return dec

    @field_validator("total_fees_by_currency", mode="before")
    @classmethod
    def validate_fees_map(cls, value: object) -> dict[str, Decimal]:
        return _validate_currency_decimal_map(value, "total_fees_by_currency")

    @field_validator("total_notional_by_quote_currency", mode="before")
    @classmethod
    def validate_notional_map(cls, value: object) -> dict[str, Decimal]:
        return _validate_currency_decimal_map(value, "total_notional_by_quote_currency")

    @model_validator(mode="after")
    def validate_counts(self) -> "ExecutionSummary":
        categorized = (
            self.completed_count
            + self.failed_count
            + self.partially_executed_count
        )
        if categorized > self.execution_count:
            raise ValueError(
                f"Sum of completed ({self.completed_count}), failed ({self.failed_count}), "
                f"and partially_executed ({self.partially_executed_count}) counts exceeds "
                f"execution_count ({self.execution_count})."
            )
        return self
