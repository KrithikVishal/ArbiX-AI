"""Immutable configuration for the offline ArbiX AI paper-trading engine.

This configuration applies strictly to offline paper trading against stored or
synthetic market-data snapshots. It never stores exchange API keys, secrets,
or live-trading credentials.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.risk.policy import _to_finite_decimal

FeeMode = Literal["exchange_configured", "fixed_rate"]
SlippageMode = Literal["order_book_only", "fixed_adverse_slippage"]


class PaperTradingConfig(BaseModel):
    """Validated, immutable configuration for deterministic paper trading.

    Safety guarantees:
        - Disabled by default (``enabled=False``).
        - Requires an explicit positive ``starting_balance`` when enabled.
        - Rejects negative, NaN, and infinite monetary values.
        - Forbids extra fields so API keys or credentials cannot be attached.
        - Supports deterministic simulation via ``simulation_seed``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    enabled: bool = Field(
        default=False,
        description="Must be explicitly set to True to enable offline paper trading.",
    )
    starting_balance: Decimal | None = Field(
        default=None,
        description=(
            "Initial virtual paper-trading balance in base_currency. "
            "Must be explicitly supplied and > 0 when enabled=True."
        ),
    )
    base_currency: str = Field(
        default="USDT",
        min_length=1,
        max_length=16,
        description="Currency denomination for starting_balance (e.g., USDT, INR).",
    )
    fee_mode: FeeMode = Field(
        default="exchange_configured",
        description="Fee calculation mode applied during simulated execution.",
    )
    fixed_fee_rate: Decimal | None = Field(
        default=None,
        description=(
            "Explicit taker fee fraction in [0, 1) used when fee_mode='fixed_rate'. "
            "Must be supplied at execution time if fee_mode='fixed_rate'."
        ),
    )
    slippage_mode: SlippageMode = Field(
        default="order_book_only",
        description="Slippage simulation mode applied during simulated execution.",
    )
    fixed_adverse_slippage_percent: Decimal | None = Field(
        default=None,
        description=(
            "Explicit adverse slippage percentage in [0, 100] used when "
            "slippage_mode='fixed_adverse_slippage'. Must be supplied at execution time "
            "if slippage_mode='fixed_adverse_slippage'."
        ),
    )
    max_order_book_age_seconds: int = Field(
        default=15,
        gt=0,
        le=3600,
        description="Maximum acceptable order-book age in seconds (1..3600).",
    )
    max_execution_slippage_percent: Decimal = Field(
        default=Decimal("0.50"),
        description="Maximum permitted adverse execution slippage percentage ([0, 100]).",
    )
    allow_partial_fills: bool = Field(
        default=False,
        description="Whether partial order fills are permitted during simulated execution.",
    )
    simulation_seed: int | None = Field(
        default=None,
        ge=0,
        description="Optional non-negative integer seed for deterministic simulations.",
    )

    @field_validator("base_currency")
    @classmethod
    def normalize_base_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("base_currency cannot be empty.")
        return normalized

    @field_validator("starting_balance", mode="before")
    @classmethod
    def validate_starting_balance(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        dec = _to_finite_decimal(value, "starting_balance")
        if dec <= Decimal("0"):
            raise ValueError(f"starting_balance must be > 0, got {dec}.")
        return dec

    @field_validator("max_order_book_age_seconds", mode="before")
    @classmethod
    def reject_bool_age(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("max_order_book_age_seconds must be an integer, not bool.")
        return value

    @field_validator("simulation_seed", mode="before")
    @classmethod
    def reject_bool_seed(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("simulation_seed must be an integer, not bool.")
        return value

    @field_validator("max_execution_slippage_percent", mode="before")
    @classmethod
    def validate_slippage_percent(cls, value: object) -> Decimal:
        dec = _to_finite_decimal(value, "max_execution_slippage_percent")
        if dec < Decimal("0") or dec > Decimal("100"):
            raise ValueError(
                f"max_execution_slippage_percent must be in range [0, 100], got {dec}."
            )
        return dec

    @field_validator("fixed_fee_rate", mode="before")
    @classmethod
    def validate_fixed_fee_rate(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        dec = _to_finite_decimal(value, "fixed_fee_rate")
        if dec < Decimal("0") or dec >= Decimal("1"):
            raise ValueError(f"fixed_fee_rate must be in range [0, 1), got {dec}.")
        return dec

    @field_validator("fixed_adverse_slippage_percent", mode="before")
    @classmethod
    def validate_fixed_adverse_slippage_percent(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        dec = _to_finite_decimal(value, "fixed_adverse_slippage_percent")
        if dec < Decimal("0") or dec > Decimal("100"):
            raise ValueError(
                f"fixed_adverse_slippage_percent must be in range [0, 100], got {dec}."
            )
        return dec

    @model_validator(mode="after")
    def require_starting_balance_when_enabled(self) -> "PaperTradingConfig":
        if self.enabled and self.starting_balance is None:
            raise ValueError(
                "starting_balance must be explicitly supplied when paper trading is enabled."
            )
        return self
