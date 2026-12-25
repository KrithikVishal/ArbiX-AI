"""Configurable risk policy model for ArbiX AI pre-trade risk evaluation.

All monetary limits are denominated in ``currency`` (e.g., ``USDT`` or ``INR``)
and represented strictly as finite ``Decimal`` values. No permissive defaults
are provided: every risk limit must be configured explicitly.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _to_finite_decimal(value: object, field_name: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be a finite Decimal, not {type(value).__name__}.")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{field_name} must be a valid decimal number, got {value!r}.") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite (NaN/Infinity rejected), got {value!r}.")
    return dec


class RiskPolicy(BaseModel):
    """Immutable, explicitly configured pre-trade risk limits.

    Currency denomination:
        All monetary limits (``max_trade_notional``, ``max_daily_loss``,
        ``max_open_exposure``, and ``min_net_profit``) are denominated in
        ``currency``. ``min_net_return_percent`` is expressed as a percentage
        in ``[0, 100]`` (e.g., ``Decimal("0.30")`` means 0.30%).

    Boundary semantics:
        - ``max_trade_notional``: inclusive upper bound (``notional <= max_trade_notional`` passes).
        - ``max_open_exposure``: inclusive upper bound (``open_exposure + notional <= max_open_exposure`` passes).
        - ``max_daily_loss``: strict stop at limit (``daily_pnl <= -max_daily_loss`` rejects).
        - ``min_net_profit``: inclusive lower bound (``net_profit >= min_net_profit`` passes).
        - ``min_net_return_percent``: inclusive lower bound (``net_return_percent >= min_net_return_percent`` passes).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    currency: str = Field(
        default="USDT",
        min_length=1,
        max_length=16,
        description="Currency denomination for all monetary limits (e.g., USDT, INR).",
    )
    max_trade_notional: Decimal = Field(
        ...,
        description="Maximum permitted notional for a single opportunity (> 0, in currency).",
    )
    max_daily_loss: Decimal = Field(
        ...,
        description="Maximum permitted cumulative daily loss magnitude (>= 0, in currency).",
    )
    max_open_exposure: Decimal = Field(
        ...,
        description="Maximum permitted aggregate open exposure (>= 0, in currency).",
    )
    min_net_profit: Decimal = Field(
        ...,
        description="Minimum acceptable net profit (>= 0, in currency).",
    )
    min_net_return_percent: Decimal = Field(
        ...,
        description="Minimum acceptable net return percentage ([0, 100]).",
    )

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("currency cannot be empty.")
        return normalized

    @field_validator("max_trade_notional", mode="before")
    @classmethod
    def validate_max_trade_notional(cls, value: object) -> Decimal:
        dec = _to_finite_decimal(value, "max_trade_notional")
        if dec <= Decimal("0"):
            raise ValueError(f"max_trade_notional must be > 0, got {dec}.")
        return dec

    @field_validator("max_daily_loss", "max_open_exposure", "min_net_profit", mode="before")
    @classmethod
    def validate_non_negative_monetary(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "limit")
        dec = _to_finite_decimal(value, field_name)
        if dec < Decimal("0"):
            raise ValueError(f"{field_name} cannot be negative, got {dec}.")
        return dec

    @field_validator("min_net_return_percent", mode="before")
    @classmethod
    def validate_min_net_return_percent(cls, value: object) -> Decimal:
        dec = _to_finite_decimal(value, "min_net_return_percent")
        if dec < Decimal("0") or dec > Decimal("100"):
            raise ValueError(
                f"min_net_return_percent must be in range [0, 100], got {dec}."
            )
        return dec
