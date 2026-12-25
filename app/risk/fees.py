"""Configurable taker-fee calculations for ArbiX AI.

Fee model assumptions:
- Triangular arbitrage executes against existing order-book liquidity, so
  taker fees (never maker fees) are used.
- Fee rates are configurable per exchange as Decimal fractions in [0, 1)
  (for example, ``Decimal("0.001")`` represents 0.10%).
- Fees are NOT hardcoded as universal exchange rates; callers must configure
  per-exchange rates explicitly (or supply an explicit fallback rate).
- For each conversion leg, the fee is deducted from the output asset:
  ``fee_amount = gross_output * fee_rate``
  ``net_output = gross_output - fee_amount``
"""

from __future__ import annotations

from decimal import Decimal
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_fee_rate(value: Decimal, label: str = "fee_rate") -> Decimal:
    if not value.is_finite():
        raise ValueError(f"{label} must be finite, got {value}.")
    if value < Decimal("0"):
        raise ValueError(f"{label} cannot be negative, got {value}.")
    if value >= Decimal("1"):
        raise ValueError(f"{label} must be strictly less than 1.0 (100%), got {value}.")
    return value


def apply_output_fee(gross_output: Decimal, fee_rate: Decimal) -> tuple[Decimal, Decimal]:
    """Deduct a taker fee from the gross output amount of a conversion leg.

    Returns ``(net_output, fee_amount)``.
    """
    if not gross_output.is_finite() or gross_output < Decimal("0"):
        raise ValueError(f"gross_output must be a finite non-negative Decimal, got {gross_output}.")
    validated_rate = _validate_fee_rate(fee_rate)
    fee_amount = gross_output * validated_rate
    net_output = gross_output - fee_amount
    return net_output, fee_amount


class FeeSchedule(BaseModel):
    """Per-exchange configurable taker-fee registry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_taker_fees: dict[str, Decimal] = Field(
        default_factory=dict,
        description="Mapping of lowercase exchange ID to taker fee fraction (e.g., 0.001 = 0.10%).",
    )
    default_taker_fee: Decimal | None = Field(
        default=None,
        description="Optional fallback taker fee fraction if an exchange is not explicitly listed.",
    )

    @field_validator("exchange_taker_fees", mode="before")
    @classmethod
    def normalize_and_validate_fees(cls, value: Mapping[str, object]) -> dict[str, Decimal]:
        if not isinstance(value, Mapping):
            raise ValueError("exchange_taker_fees must be a mapping of exchange ID to fee rate.")
        normalized: dict[str, Decimal] = {}
        for exchange, raw_rate in value.items():
            key = str(exchange).strip().lower()
            if not key:
                raise ValueError("Exchange identifier in fee schedule cannot be empty.")
            rate = raw_rate if isinstance(raw_rate, Decimal) else Decimal(str(raw_rate))
            normalized[key] = _validate_fee_rate(rate, f"taker fee for '{key}'")
        return normalized

    @field_validator("default_taker_fee", mode="before")
    @classmethod
    def validate_default_fee(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        rate = value if isinstance(value, Decimal) else Decimal(str(value))
        return _validate_fee_rate(rate, "default_taker_fee")

    def get_taker_fee(self, exchange: str) -> Decimal:
        """Return the configured taker fee fraction for the given exchange.

        Raises:
            KeyError: If no fee rate is configured for ``exchange`` and no
                ``default_taker_fee`` was provided.
        """
        key = exchange.strip().lower()
        if key in self.exchange_taker_fees:
            return self.exchange_taker_fees[key]
        if self.default_taker_fee is not None:
            return self.default_taker_fee
        raise KeyError(
            f"No taker fee configured for exchange '{key}'. "
            "Configure it explicitly in FeeSchedule."
        )
