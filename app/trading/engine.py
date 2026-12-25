"""Architectural interface for the offline ArbiX AI paper-trading engine.

Milestone 6.0 scope:
    This module establishes configuration validation, risk-approval gating,
    and the typed interface for future paper-execution logic. It does NOT
    execute orders, match against order books, mutate balances, or modify
    opportunities.

Planned Milestone 6.1 responsibilities:
    - ``build_orders``: translate an approved opportunity into ``PaperOrder`` records.
    - ``execute``: simulate depth-aware fills against validated market snapshots
      using configured fee and slippage modes, producing a ``PaperExecution``.
    - ``summarize``: aggregate executions into an ``ExecutionSummary``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.data.models import _normalize_utc_timestamp
from app.risk.integration import EvaluatedOpportunity
from app.risk.models import RiskAssessment
from app.risk.portfolio_models import PortfolioCandidateResult, PortfolioRiskResult
from app.trading.config import PaperTradingConfig
from app.trading.exceptions import (
    InvalidExecutionRequestError,
    PaperTradingDisabledError,
    RiskApprovalRequiredError,
)
from app.trading.models import ExecutionSummary, PaperExecution, PaperOrder

RiskDecisionInput = Union[
    RiskAssessment,
    EvaluatedOpportunity,
    PortfolioCandidateResult,
    PortfolioRiskResult,
]


class PaperExecutionRequest(BaseModel):
    """Typed, immutable request passed to Milestone 6.1 execution methods."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    opportunity_id: str = Field(..., min_length=1, max_length=128)
    risk_decision: RiskDecisionInput
    requested_at: datetime = Field(..., description="Timezone-aware UTC request timestamp.")

    @field_validator("opportunity_id")
    @classmethod
    def validate_opportunity_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("opportunity_id cannot be empty.")
        return cleaned

    @field_validator("requested_at", mode="before")
    @classmethod
    def validate_requested_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


def _extract_approved_assessment(risk_decision: object) -> RiskAssessment | None:
    """Validate risk approval and return the primary approved RiskAssessment.

    Returns ``None`` for an approved ``PortfolioRiskResult`` that contains one
    or more portfolio-approved candidates (no single candidate selected yet).
    Raises ``RiskApprovalRequiredError`` whenever approval is absent or rejected.
    """
    if risk_decision is None:
        raise RiskApprovalRequiredError("A valid approved risk decision is required.")

    if isinstance(risk_decision, RiskAssessment):
        if not risk_decision.approved or risk_decision.risk_status != "approved":
            reasons = ", ".join(risk_decision.rejection_reasons) or "unspecified"
            raise RiskApprovalRequiredError(
                f"RiskAssessment is rejected and cannot initialize paper trading: {reasons}."
            )
        return risk_decision

    if isinstance(risk_decision, EvaluatedOpportunity):
        assessment = risk_decision.risk_assessment
        if not assessment.approved or assessment.risk_status != "approved":
            reasons = ", ".join(assessment.rejection_reasons) or "unspecified"
            raise RiskApprovalRequiredError(
                f"EvaluatedOpportunity is rejected by risk evaluation: {reasons}."
            )
        return assessment

    if isinstance(risk_decision, PortfolioCandidateResult):
        if (
            not risk_decision.risk_assessment.approved
            or risk_decision.risk_assessment.risk_status != "approved"
        ):
            reasons = ", ".join(risk_decision.risk_assessment.rejection_reasons) or "unspecified"
            raise RiskApprovalRequiredError(
                f"Portfolio candidate failed individual risk evaluation: {reasons}."
            )
        if not risk_decision.portfolio_approved or risk_decision.portfolio_status != "approved":
            reasons = ", ".join(risk_decision.portfolio_rejection_reasons) or "unspecified"
            raise RiskApprovalRequiredError(
                f"Portfolio candidate was rejected at portfolio screening level: {reasons}."
            )
        return risk_decision.risk_assessment

    if isinstance(risk_decision, PortfolioRiskResult):
        approved_candidates = [
            item
            for item in risk_decision.evaluated_opportunities
            if item.risk_assessment.approved and item.portfolio_approved
        ]
        if risk_decision.approved_count <= 0 or not approved_candidates:
            raise RiskApprovalRequiredError(
                "PortfolioRiskResult contains no approved candidates."
            )
        return None

    raise RiskApprovalRequiredError(
        f"Unsupported risk_decision type: {type(risk_decision).__name__}."
    )


class PaperTradingEngine:
    """Offline paper-trading engine interface (Milestone 6.0 foundation).

    Construction enforces two mandatory safety gates:
    1. ``config.enabled`` must be explicitly ``True``.
    2. ``risk_decision`` must represent an approved individual risk evaluation
       or portfolio screening decision.

    No orders are executed, no balances are mutated, and no input objects are
    modified during initialization.
    """

    def __init__(
        self,
        config: PaperTradingConfig,
        risk_decision: RiskDecisionInput,
        *,
        market_snapshot: object | None = None,
        portfolio_account: object | None = None,
    ) -> None:
        if not isinstance(config, PaperTradingConfig):
            raise InvalidExecutionRequestError(
                f"config must be a PaperTradingConfig instance, got {type(config).__name__}."
            )
        if not config.enabled:
            raise PaperTradingDisabledError(
                "Paper trading is disabled. Set PaperTradingConfig(enabled=True, "
                "starting_balance=...) explicitly to initialize the engine."
            )

        approved_assessment = _extract_approved_assessment(risk_decision)

        self._config = config
        self._risk_decision = risk_decision
        self._risk_assessment = approved_assessment
        self._market_snapshot = market_snapshot
        self._portfolio_account = portfolio_account

    @property
    def config(self) -> PaperTradingConfig:
        """Read-only paper-trading configuration."""
        return self._config

    @property
    def risk_decision(self) -> RiskDecisionInput:
        """Read-only originating risk or portfolio screening decision."""
        return self._risk_decision

    @property
    def risk_assessment(self) -> RiskAssessment | None:
        """Read-only approved RiskAssessment for single-opportunity initialization."""
        return self._risk_assessment

    @property
    def market_snapshot(self) -> object | None:
        """Optional future dependency for offline market-data snapshots (Milestone 6.1)."""
        return self._market_snapshot

    @property
    def portfolio_account(self) -> object | None:
        """Optional future dependency for paper portfolio accounting (Milestone 6.1)."""
        return self._portfolio_account

    def build_orders(self, request: PaperExecutionRequest) -> tuple[PaperOrder, ...]:
        """Translate an approved execution request into simulated orders.

        Milestone 6.1 responsibility: not implemented in Milestone 6.0.
        """
        raise NotImplementedError("Paper order construction will be implemented in Milestone 6.1.")

    def execute(self, request: PaperExecutionRequest) -> PaperExecution:
        """Simulate offline order-book execution for an approved request.

        Milestone 6.1 responsibility: not implemented in Milestone 6.0.
        """
        raise NotImplementedError("Paper order execution will be implemented in Milestone 6.1.")

    def summarize(self, executions: tuple[PaperExecution, ...]) -> ExecutionSummary:
        """Aggregate paper execution records into an ``ExecutionSummary``.

        Milestone 6.1 responsibility: not implemented in Milestone 6.0.
        """
        raise NotImplementedError("Execution summary aggregation will be implemented in Milestone 6.1.")
