"""Immutable Pydantic v2 models for portfolio-level pre-trade risk screening.

Financial semantics:
- ``initial_daily_pnl`` and ``current_daily_pnl`` represent realized or
  externally supplied P&L. Portfolio screening does NOT execute trades and
  never mutates realized daily P&L with hypothetical candidate profits.
- ``projected_daily_pnl`` and ``projected_daily_pnl_after_decision`` represent
  hypothetical values assuming approved candidates realize their estimated
  ``net_profit``.
- ``initial_open_exposure`` and ``current_open_exposure`` represent simulated
  screening exposure, NOT reserved exchange balances.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.risk.integration import OpportunityType
from app.risk.models import RiskAssessment
from app.risk.policy import RiskPolicy, _to_finite_decimal

CandidateOrdering = Literal["input", "net-profit-desc", "net-return-desc"]
PortfolioDecisionStatus = Literal["approved", "rejected"]


class PortfolioRiskState(BaseModel):
    """Snapshot of simulated portfolio risk capacity before or after screening."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    initial_daily_pnl: Decimal = Field(
        ...,
        description="Realized or externally supplied daily P&L at start of screening.",
    )
    current_daily_pnl: Decimal = Field(
        ...,
        description="Current realized daily P&L (unchanged by hypothetical approvals).",
    )
    projected_daily_pnl: Decimal = Field(
        ...,
        description="Hypothetical daily P&L including projected profits of approved candidates.",
    )
    initial_open_exposure: Decimal = Field(
        ...,
        description="Open exposure at start of screening (>= 0, in currency).",
    )
    current_open_exposure: Decimal = Field(
        ...,
        description="Simulated aggregate open exposure after screening (>= 0, in currency).",
    )
    currency: str = Field(
        ...,
        min_length=1,
        max_length=16,
        description="Currency denomination for all monetary values in this state.",
    )
    approved_count: int = Field(..., ge=0)
    rejected_count: int = Field(..., ge=0)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("currency cannot be empty.")
        return normalized

    @field_validator("initial_daily_pnl", "current_daily_pnl", "projected_daily_pnl", mode="before")
    @classmethod
    def validate_pnl(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "pnl")
        return _to_finite_decimal(value, field_name)

    @field_validator("initial_open_exposure", "current_open_exposure", mode="before")
    @classmethod
    def validate_exposure(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "exposure")
        dec = _to_finite_decimal(value, field_name)
        if dec < Decimal("0"):
            raise ValueError(f"{field_name} cannot be negative, got {dec}.")
        return dec

    @field_validator("approved_count", "rejected_count", mode="before")
    @classmethod
    def reject_bool_counts(cls, value: object, info: object) -> object:
        field_name = getattr(info, "field_name", "count")
        if isinstance(value, bool):
            raise ValueError(f"{field_name} must be an integer, not bool.")
        return value


class PortfolioCandidateResult(BaseModel):
    """Per-candidate record preserving both individual and portfolio-level decisions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_index: int = Field(..., ge=0)
    opportunity: OpportunityType
    risk_assessment: RiskAssessment
    portfolio_approved: bool
    portfolio_status: PortfolioDecisionStatus
    portfolio_rejection_reasons: tuple[str, ...] = Field(default_factory=tuple)
    proposed_notional: Decimal | None = None
    exposure_after_decision: Decimal = Field(..., ge=Decimal("0"))
    projected_daily_pnl_after_decision: Decimal

    @field_validator("exposure_after_decision", "projected_daily_pnl_after_decision", mode="before")
    @classmethod
    def validate_finite_after(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "value")
        return _to_finite_decimal(value, field_name)

    @model_validator(mode="after")
    def validate_consistency(self) -> "PortfolioCandidateResult":
        expected: PortfolioDecisionStatus = "approved" if self.portfolio_approved else "rejected"
        if self.portfolio_status != expected:
            raise ValueError(
                f"Inconsistent PortfolioCandidateResult: portfolio_approved="
                f"{self.portfolio_approved} requires portfolio_status='{expected}', "
                f"got '{self.portfolio_status}'."
            )
        if not self.portfolio_approved and (
            self.risk_assessment.approved and not self.portfolio_rejection_reasons
        ):
            raise ValueError(
                "Individually approved candidate rejected at portfolio level must include "
                "at least one portfolio_rejection_reason."
            )
        return self


class PortfolioRiskResult(BaseModel):
    """Aggregate result of a deterministic portfolio-level risk screening run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluated_opportunities: tuple[PortfolioCandidateResult, ...] = Field(default_factory=tuple)
    initial_state: PortfolioRiskState
    final_state: PortfolioRiskState
    total_candidates: int = Field(..., ge=0)
    approved_count: int = Field(..., ge=0)
    rejected_count: int = Field(..., ge=0)
    candidate_ordering: CandidateOrdering = "input"
    screening_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    screening_policy: RiskPolicy

    @model_validator(mode="after")
    def validate_currency_and_counts(self) -> "PortfolioRiskResult":
        if (
            self.initial_state.currency != self.screening_policy.currency
            or self.final_state.currency != self.screening_policy.currency
        ):
            raise ValueError(
                "Currency mismatch between initial_state, final_state, and screening_policy."
            )
        if self.total_candidates != len(self.evaluated_opportunities):
            raise ValueError(
                f"total_candidates ({self.total_candidates}) does not match "
                f"len(evaluated_opportunities) ({len(self.evaluated_opportunities)})."
            )
        if self.approved_count + self.rejected_count != self.total_candidates:
            raise ValueError(
                "approved_count + rejected_count must equal total_candidates."
            )
        return self
