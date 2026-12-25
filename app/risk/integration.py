"""Unified risk evaluation integration layer for ArbiX AI.

Pairs an existing ``TriangularOpportunity`` or ``CrossExchangeOpportunity``
with its ``RiskAssessment`` without modifying the original opportunity,
recalculating profitability, or altering ``execution_eligibility``.

Fail-closed guarantee:
If ``RiskEngine.evaluate()`` raises an unexpected error (or invalid input
causes evaluation to fail), this layer never silently approves the opportunity.
It records a rejected ``RiskAssessment`` with an explicit
``RISK_EVALUATION_ERROR`` reason.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence, Union

from pydantic import BaseModel, ConfigDict

from app.risk.engine import RiskEngine
from app.risk.models import RiskAssessment, RiskContext
from app.strategies.opportunity import CrossExchangeOpportunity, TriangularOpportunity

OpportunityType = Union[TriangularOpportunity, CrossExchangeOpportunity]


class EvaluatedOpportunity(BaseModel):
    """Immutable pairing of an opportunity and its separate pre-trade risk assessment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    opportunity: OpportunityType
    risk_assessment: RiskAssessment


def _fail_closed_assessment(
    *,
    currency: str,
    exc: Exception,
    now: datetime | None,
) -> RiskAssessment:
    if (
        isinstance(now, datetime)
        and now.tzinfo is not None
        and now.tzinfo.utcoffset(now) is not None
    ):
        eval_ts = now.astimezone(timezone.utc)
    else:
        eval_ts = datetime.now(timezone.utc)

    return RiskAssessment(
        approved=False,
        risk_status="rejected",
        rejection_reasons=(f"RISK_EVALUATION_ERROR: {type(exc).__name__}: {exc}",),
        currency=currency,
        evaluation_timestamp=eval_ts,
    )


def evaluate_opportunity(
    opportunity: OpportunityType,
    risk_engine: RiskEngine,
    context: RiskContext,
    *,
    now: datetime | None = None,
) -> EvaluatedOpportunity:
    """Evaluate a single opportunity using ``risk_engine`` without mutating it.

    This is a separate pre-trade approval gate, not trade execution.
    """
    try:
        assessment = risk_engine.evaluate(opportunity, context, now=now)
    except Exception as exc:
        assessment = _fail_closed_assessment(
            currency=risk_engine.policy.currency,
            exc=exc,
            now=now,
        )

    return EvaluatedOpportunity(
        opportunity=opportunity,
        risk_assessment=assessment,
    )


def evaluate_opportunities(
    opportunities: Sequence[OpportunityType],
    risk_engine: RiskEngine,
    context: RiskContext,
    *,
    now: datetime | None = None,
) -> list[EvaluatedOpportunity]:
    """Evaluate every opportunity in order, retaining rejected opportunities."""
    return [
        evaluate_opportunity(opp, risk_engine, context, now=now)
        for opp in opportunities
    ]
