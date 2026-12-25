"""Immutable Pydantic v2 execution models for ArbiX AI paper trading.

All monetary values use finite ``Decimal`` arithmetic and all timestamps are
validated as timezone-aware datetimes normalized to UTC. These models record
paper-trading artifacts only; they never represent real exchange orders.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator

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

    Lifecycle semantics:
        - ``pending`` (non-terminal): no ``completed_at``, no fills, no failure reasons.
        - ``partially_executed`` (non-terminal): no ``completed_at``, no failure reasons,
          at least one order and one fill, and not all orders fully filled.
        - ``completed`` (terminal): requires ``completed_at``, at least one order,
          at least one fill, no failure reasons, and every order in ``filled`` status
          with exact aggregate filled quantity equal to ``requested_quantity``.
        - ``failed`` (terminal): requires ``completed_at``, at least one non-empty
          failure reason, and no active orders (``pending`` or ``partially_filled``).
          Terminal orders (``rejected``, ``cancelled``, ``filled``) are permitted
          subject to fill-quantity invariants.
        - ``cancelled`` (terminal): requires ``completed_at``, no failure reasons, and
          no active orders (``pending`` or ``partially_filled``). Terminal orders
          (``cancelled``, ``rejected``, ``filled``) are permitted subject to
          fill-quantity invariants.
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

    @field_validator("failure_reasons", mode="before")
    @classmethod
    def validate_failure_reasons(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ValueError("failure_reasons must be a sequence of non-empty strings.")
        normalized: list[str] = []
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(
                    f"failure_reasons[{idx}] must be a string, got {type(item).__name__}."
                )
            cleaned = item.strip()
            if not cleaned:
                raise ValueError(
                    f"failure_reasons[{idx}] cannot be empty or whitespace-only."
                )
            normalized.append(cleaned)
        return tuple(normalized)

    @model_validator(mode="after")
    def validate_execution_consistency(self) -> "PaperExecution":
        if self.completed_at is not None and self.completed_at < self.started_at:
            raise ValueError(
                f"completed_at ({self.completed_at.isoformat()}) cannot be earlier than "
                f"started_at ({self.started_at.isoformat()})."
            )

        orders_by_id: dict[str, PaperOrder] = {}
        for order in self.orders:
            if order.order_id in orders_by_id:
                raise ValueError(f"Duplicate order_id '{order.order_id}' in execution.")
            if order.opportunity_id != self.opportunity_id:
                raise ValueError(
                    f"Order '{order.order_id}' opportunity_id '{order.opportunity_id}' "
                    f"does not match execution opportunity_id '{self.opportunity_id}'."
                )
            if order.created_at < self.started_at:
                raise ValueError(
                    f"Order '{order.order_id}' created_at ({order.created_at.isoformat()}) "
                    f"cannot precede execution started_at ({self.started_at.isoformat()})."
                )
            if self.completed_at is not None:
                if order.created_at > self.completed_at:
                    raise ValueError(
                        f"Order '{order.order_id}' created_at ({order.created_at.isoformat()}) "
                        f"cannot follow execution completed_at ({self.completed_at.isoformat()})."
                    )
                if order.updated_at > self.completed_at:
                    raise ValueError(
                        f"Order '{order.order_id}' updated_at ({order.updated_at.isoformat()}) "
                        f"cannot follow execution completed_at ({self.completed_at.isoformat()})."
                    )
            orders_by_id[order.order_id] = order

        filled_by_order: dict[str, Decimal] = {
            order_id: Decimal("0") for order_id in orders_by_id
        }
        fill_ids: set[str] = set()
        for fill in self.fills:
            if fill.fill_id in fill_ids:
                raise ValueError(f"Duplicate fill_id '{fill.fill_id}' in execution.")
            order = orders_by_id.get(fill.order_id)
            if order is None:
                raise ValueError(
                    f"Fill '{fill.fill_id}' references unknown order_id '{fill.order_id}'."
                )
            if fill.exchange_id != order.exchange_id:
                raise ValueError(
                    f"Fill '{fill.fill_id}' exchange_id '{fill.exchange_id}' does not match "
                    f"order '{order.order_id}' exchange_id '{order.exchange_id}'."
                )
            if fill.symbol != order.symbol:
                raise ValueError(
                    f"Fill '{fill.fill_id}' symbol '{fill.symbol}' does not match "
                    f"order '{order.order_id}' symbol '{order.symbol}'."
                )
            if fill.side != order.side:
                raise ValueError(
                    f"Fill '{fill.fill_id}' side '{fill.side}' does not match "
                    f"order '{order.order_id}' side '{order.side}'."
                )
            if fill.filled_at < order.created_at:
                raise ValueError(
                    f"Fill '{fill.fill_id}' filled_at ({fill.filled_at.isoformat()}) "
                    f"cannot precede order '{order.order_id}' created_at "
                    f"({order.created_at.isoformat()})."
                )
            if fill.filled_at < self.started_at:
                raise ValueError(
                    f"Fill '{fill.fill_id}' filled_at ({fill.filled_at.isoformat()}) "
                    f"cannot precede execution started_at ({self.started_at.isoformat()})."
                )
            if self.completed_at is not None and fill.filled_at > self.completed_at:
                raise ValueError(
                    f"Fill '{fill.fill_id}' filled_at ({fill.filled_at.isoformat()}) "
                    f"cannot follow execution completed_at ({self.completed_at.isoformat()})."
                )

            new_total = filled_by_order[order.order_id] + fill.filled_quantity
            if new_total > order.requested_quantity:
                raise ValueError(
                    f"Aggregate filled quantity ({new_total}) for order '{order.order_id}' "
                    f"exceeds requested_quantity ({order.requested_quantity})."
                )
            filled_by_order[order.order_id] = new_total
            fill_ids.add(fill.fill_id)

        for order_id, order in orders_by_id.items():
            total_filled = filled_by_order[order_id]
            if order.status == "pending" and total_filled != Decimal("0"):
                raise ValueError(
                    f"Pending order '{order_id}' cannot have fills "
                    f"(aggregate filled={total_filled})."
                )
            if order.status == "partially_filled" and not (
                Decimal("0") < total_filled < order.requested_quantity
            ):
                raise ValueError(
                    f"partially_filled order '{order_id}' must have "
                    f"0 < filled ({total_filled}) < requested_quantity ({order.requested_quantity})."
                )
            if order.status == "filled" and total_filled != order.requested_quantity:
                raise ValueError(
                    f"filled order '{order_id}' aggregate filled quantity ({total_filled}) "
                    f"must exactly equal requested_quantity ({order.requested_quantity})."
                )
            if order.status == "rejected" and total_filled != Decimal("0"):
                raise ValueError(
                    f"Rejected order '{order_id}' cannot have fills "
                    f"(aggregate filled={total_filled})."
                )
            if order.status == "cancelled" and total_filled >= order.requested_quantity:
                raise ValueError(
                    f"Cancelled order '{order_id}' aggregate filled quantity ({total_filled}) "
                    f"must be less than requested_quantity ({order.requested_quantity})."
                )

        if self.status == "completed":
            if self.completed_at is None:
                raise ValueError("completed execution must set completed_at.")
            if not self.orders:
                raise ValueError("completed execution must contain at least one order.")
            if not self.fills:
                raise ValueError("completed execution must contain at least one fill.")
            if self.failure_reasons:
                raise ValueError("completed execution cannot contain failure_reasons.")
            unfilled = [
                order.order_id for order in self.orders if order.status != "filled"
            ]
            if unfilled:
                raise ValueError(
                    f"completed execution requires every order to be filled; "
                    f"non-filled orders: {unfilled}."
                )
        elif self.status == "partially_executed":
            if self.completed_at is not None:
                raise ValueError("partially_executed execution cannot set completed_at.")
            if self.failure_reasons:
                raise ValueError("partially_executed execution cannot contain failure_reasons.")
            if not self.orders:
                raise ValueError("partially_executed execution must contain at least one order.")
            if not self.fills:
                raise ValueError("partially_executed execution must contain at least one fill.")
            if all(order.status == "filled" for order in self.orders):
                raise ValueError(
                    "partially_executed execution cannot have all orders fully filled."
                )
        elif self.status == "failed":
            if self.completed_at is None:
                raise ValueError("failed execution must set completed_at.")
            if not self.failure_reasons:
                raise ValueError("failed execution must include at least one failure reason.")
            active_orders = [
                order.order_id
                for order in self.orders
                if order.status in ("pending", "partially_filled")
            ]
            if active_orders:
                raise ValueError(
                    f"failed execution cannot contain active orders: {active_orders}."
                )
        elif self.status == "cancelled":
            if self.completed_at is None:
                raise ValueError("cancelled execution must set completed_at.")
            if self.failure_reasons:
                raise ValueError("cancelled execution cannot contain failure_reasons.")
            active_orders = [
                order.order_id
                for order in self.orders
                if order.status in ("pending", "partially_filled")
            ]
            if active_orders:
                raise ValueError(
                    f"cancelled execution cannot contain active orders: {active_orders}."
                )
        elif self.status == "pending":
            if self.completed_at is not None:
                raise ValueError("pending execution cannot set completed_at.")
            if self.fills:
                raise ValueError("pending execution cannot contain fills.")
            if self.failure_reasons:
                raise ValueError("pending execution cannot contain failure_reasons.")

        return self

    @property
    def has_residual_exposure(self) -> bool:
        """Conservative flag indicating that at least one fill occurred in an incomplete execution.

        This is a boolean indicator of potential unhedged exposure, NOT a numeric
        or mark-to-market exposure calculation.
        """
        return bool(self.fills) and self.status != "completed"

    @property
    def execution_outcome(self) -> str:
        """Classify the execution result explicitly for arbitrage reporting.

        Returns one of:
            - ``completed``: all orders fully filled with no failures.
            - ``partial_with_exposure``: some fills executed, no failure reasons yet.
            - ``failed_with_exposure``: terminal failure after one or more fills executed.
            - ``failed_no_fills``: terminal failure with zero fills executed.
            - ``cancelled_with_exposure``: cancelled after one or more fills executed.
            - ``cancelled_no_fills``: cancelled with zero fills executed.
            - ``pending``: no fills and not terminal.
        """
        if self.status == "completed":
            return "completed"
        if self.status == "partially_executed":
            return "partial_with_exposure"
        if self.status == "failed":
            return "failed_with_exposure" if self.fills else "failed_no_fills"
        if self.status == "cancelled":
            return "cancelled_with_exposure" if self.fills else "cancelled_no_fills"
        return "pending"


class ExecutionSummary(BaseModel):
    """Deeply immutable aggregate summary across one or more paper executions.

    Currency aggregations are stored as read-only ``MappingProxyType`` views
    backed by private normalized copies so callers cannot mutate entries after
    construction. Custom serializers emit standard dictionaries for JSON and
    Python serialization.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        arbitrary_types_allowed=True,
    )

    execution_count: int = Field(..., ge=0)
    completed_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    partially_executed_count: int = Field(..., ge=0)
    total_filled_quantity: Decimal = Field(default=Decimal("0"))
    total_fees_by_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    total_notional_by_quote_currency: MappingProxyType[str, Decimal] = Field(
        default_factory=lambda: MappingProxyType({})
    )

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
    def validate_fees_map(cls, value: object) -> MappingProxyType[str, Decimal]:
        return MappingProxyType(_validate_currency_decimal_map(value, "total_fees_by_currency"))

    @field_validator("total_notional_by_quote_currency", mode="before")
    @classmethod
    def validate_notional_map(cls, value: object) -> MappingProxyType[str, Decimal]:
        return MappingProxyType(
            _validate_currency_decimal_map(value, "total_notional_by_quote_currency")
        )

    @field_serializer("total_fees_by_currency", "total_notional_by_quote_currency")
    def serialize_currency_map(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)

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
