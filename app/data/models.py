"""Validated market data models for ArbiX AI.

Uses Decimal for all financial values (prices, volumes, quantities) and
timezone-aware UTC datetimes for timestamps to prevent floating-point
rounding errors and ambiguous time comparisons.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _to_decimal(value: Any, field_name: str) -> Decimal:
    """Convert numeric inputs safely to finite Decimal values."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a valid finite number, not bool.")
    if value is None:
        raise ValueError(f"{field_name} cannot be None.")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{field_name} must be a valid decimal number.") from exc

    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite (NaN/Infinity rejected).")
    return dec


def _normalize_utc_timestamp(value: Any) -> datetime:
    """Parse and validate a timezone-aware UTC timestamp."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Support Unix timestamps in seconds or milliseconds.
        if value <= 0:
            raise ValueError("Timestamp must be a positive Unix epoch value.")
        ts_seconds = value / 1000.0 if value > 1e12 else float(value)
        return datetime.fromtimestamp(ts_seconds, tz=timezone.utc)

    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Timestamp string cannot be empty.")
        if cleaned.endswith("Z"):
            cleaned = f"{cleaned[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO timestamp '{value}'.") from exc
    elif isinstance(value, datetime):
        dt = value
    else:
        raise ValueError(
            "Timestamp must be a timezone-aware datetime, ISO string, or Unix epoch."
        )

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValueError(
            "Timestamp must be timezone-aware (naive datetimes are rejected)."
        )

    return dt.astimezone(timezone.utc)


class OrderBookLevel(BaseModel):
    """A single price level (price, quantity) inside an order book."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    price: Decimal = Field(..., description="Price level (must be > 0).")
    quantity: Decimal = Field(..., description="Available quantity at price (must be >= 0).")

    @field_validator("price", mode="before")
    @classmethod
    def validate_price(cls, value: Any) -> Decimal:
        dec = _to_decimal(value, "price")
        if dec <= Decimal("0"):
            raise ValueError(f"Order book price must be positive, got {dec}.")
        return dec

    @field_validator("quantity", mode="before")
    @classmethod
    def validate_quantity(cls, value: Any) -> Decimal:
        dec = _to_decimal(value, "quantity")
        if dec < Decimal("0"):
            raise ValueError(f"Order book quantity cannot be negative, got {dec}.")
        return dec


class MarketTicker(BaseModel):
    """Validated market ticker snapshot from a public exchange feed."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    exchange: str = Field(..., min_length=1, max_length=64)
    symbol: str = Field(..., min_length=3, max_length=64)
    bid: Decimal = Field(..., description="Highest current buy price (> 0).")
    ask: Decimal = Field(..., description="Lowest current sell price (> 0).")
    last: Decimal = Field(..., description="Last traded price (> 0).")
    volume: Decimal = Field(..., description="Reported traded volume (>= 0).")
    timestamp: datetime = Field(..., description="Timezone-aware UTC timestamp.")

    @field_validator("exchange")
    @classmethod
    def normalize_exchange(cls, value: str) -> str:
        if not value:
            raise ValueError("Exchange name cannot be empty.")
        return value.lower()

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.upper()
        if "/" not in normalized:
            raise ValueError(
                f"Trading symbol '{value}' must be in BASE/QUOTE format (e.g., BTC/USDT)."
            )
        return normalized

    @field_validator("bid", "ask", "last", mode="before")
    @classmethod
    def validate_positive_prices(cls, value: Any, info: Any) -> Decimal:
        dec = _to_decimal(value, info.field_name)
        if dec <= Decimal("0"):
            raise ValueError(f"{info.field_name} must be greater than zero, got {dec}.")
        return dec

    @field_validator("volume", mode="before")
    @classmethod
    def validate_volume(cls, value: Any) -> Decimal:
        dec = _to_decimal(value, "volume")
        if dec < Decimal("0"):
            raise ValueError(f"volume cannot be negative, got {dec}.")
        return dec

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, value: Any) -> datetime:
        return _normalize_utc_timestamp(value)

    @model_validator(mode="after")
    def validate_bid_ask_spread(self) -> "MarketTicker":
        if self.ask < self.bid:
            raise ValueError(
                f"Crossed ticker detected for {self.exchange} {self.symbol}: "
                f"ask ({self.ask}) < bid ({self.bid})."
            )
        return self


class OrderBookSnapshot(BaseModel):
    """Validated L2 order book snapshot from a public exchange feed."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    exchange: str = Field(..., min_length=1, max_length=64)
    symbol: str = Field(..., min_length=3, max_length=64)
    bids: tuple[OrderBookLevel, ...] = Field(..., description="Bid levels (buy orders).")
    asks: tuple[OrderBookLevel, ...] = Field(..., description="Ask levels (sell orders).")
    timestamp: datetime = Field(..., description="Timezone-aware UTC timestamp.")

    @field_validator("exchange")
    @classmethod
    def normalize_exchange(cls, value: str) -> str:
        if not value:
            raise ValueError("Exchange name cannot be empty.")
        return value.lower()

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.upper()
        if "/" not in normalized:
            raise ValueError(
                f"Trading symbol '{value}' must be in BASE/QUOTE format (e.g., BTC/USDT)."
            )
        return normalized

    @field_validator("bids", "asks", mode="before")
    @classmethod
    def coerce_levels(cls, value: Any) -> list[OrderBookLevel]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("Order book side must be a sequence of price levels.")
        coerced: list[OrderBookLevel] = []
        for entry in value:
            if isinstance(entry, OrderBookLevel):
                coerced.append(entry)
            elif isinstance(entry, dict):
                coerced.append(OrderBookLevel(**entry))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                coerced.append(OrderBookLevel(price=entry[0], quantity=entry[1]))
            else:
                raise ValueError(f"Invalid order book level entry: {entry!r}.")
        return coerced

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, value: Any) -> datetime:
        return _normalize_utc_timestamp(value)

    @model_validator(mode="after")
    def validate_not_crossed(self) -> "OrderBookSnapshot":
        if self.bids and self.asks:
            best_bid = max(level.price for level in self.bids)
            best_ask = min(level.price for level in self.asks)
            if best_bid >= best_ask:
                raise ValueError(
                    f"Crossed order book detected for {self.exchange} {self.symbol}: "
                    f"best_bid ({best_bid}) >= best_ask ({best_ask})."
                )
        return self

    @property
    def best_bid(self) -> Decimal | None:
        return max((level.price for level in self.bids), default=None)

    @property
    def best_ask(self) -> Decimal | None:
        return min((level.price for level in self.asks), default=None)


class ExchangeStatus(BaseModel):
    """Health and public connectivity status for an exchange adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    exchange: str = Field(..., min_length=1, max_length=64)
    connected: bool = Field(..., description="Whether public API responded successfully.")
    rate_limit_enabled: bool = Field(
        default=True,
        description="Whether CCXT client-side rate limiting is active.",
    )
    latency_ms: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        description="Measured round-trip latency in milliseconds, if available.",
    )
    message: str = Field(default="", max_length=500)
    checked_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timezone-aware UTC timestamp of the connectivity check.",
    )

    @field_validator("exchange")
    @classmethod
    def normalize_exchange(cls, value: str) -> str:
        return value.lower()

    @field_validator("checked_at", mode="before")
    @classmethod
    def validate_checked_at(cls, value: Any) -> datetime:
        return _normalize_utc_timestamp(value)
