"""Typed Pydantic v2 models for pre-trade risk context and assessment results."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.risk.policy import _to_finite_decimal

RiskStatus = Literal["approved", "rejected"]


class RiskContext(BaseModel):
    """Current portfolio risk state supplied to the pre-trade RiskEngine."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    currency: str = Field(
        default="USDT",
        min_length=1,
        max_length=16,
        description="Currency denomination for daily_pnl and open_exposure.",
    )
    daily_pnl: Decimal = Field(
        ...,
        description=(
            "Current cumulative daily P&L in currency (negative values indicate "
            "cumulative daily losses)."
        ),
    )
    open_exposure: Decimal = Field(
        ...,
        description="Current aggregate open exposure in currency (>= 0).",
    )

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("currency cannot be empty.")
        return normalized

    @field_validator("daily_pnl", mode="before")
    @classmethod
    def validate_daily_pnl(cls, value: object) -> Decimal:
        return _to_finite_decimal(value, "daily_pnl")

    @field_validator("open_exposure", mode="before")
    @classmethod
    def validate_open_exposure(cls, value: object) -> Decimal:
        dec = _to_finite_decimal(value, "open_exposure")
        if dec < Decimal("0"):
            raise ValueError(f"open_exposure cannot be negative, got {dec}.")
        return dec


class RiskAssessment(BaseModel):
    """Deterministic outcome of evaluating an opportunity against a RiskPolicy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    risk_status: RiskStatus
    rejection_reasons: tuple[str, ...] = Field(default_factory=tuple)
    currency: str
    evaluated_notional: Decimal | None = None
    evaluated_net_profit: Decimal | None = None
    evaluated_net_return_percent: Decimal | None = None
    evaluation_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @model_validator(mode="after")
    def validate_status_consistency(self) -> "RiskAssessment":
        expected: RiskStatus = "approved" if self.approved else "rejected"
        if self.risk_status != expected:
            raise ValueError(
                f"Inconsistent RiskAssessment: approved={self.approved} "
                f"requires risk_status='{expected}', got '{self.risk_status}'."
            )
        if not self.approved and not self.rejection_reasons:
            raise ValueError("Rejected RiskAssessment must include at least one rejection reason.")
        return self
