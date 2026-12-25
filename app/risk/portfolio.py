"""Deterministic portfolio-level pre-trade risk screening engine for ArbiX AI.

Sequentially screens a batch of opportunities using the existing ``RiskEngine``
while tracking simulated aggregate exposure and hypothetical projected daily P&L.

Important semantics:
- Does NOT reserve real balances, execute orders, or modify original opportunities.
- Candidate ordering matters because portfolio capacity is finite:
  - ``"input"`` (default): preserves exact caller input order.
  - ``"net-profit-desc"``: highest finite net profit first (ties broken by input index).
  - ``"net-return-desc"``: highest finite net return % first (ties broken by input index).
- Different orderings can produce different approved sets.
- Realized ``current_daily_pnl`` is kept separate from ``projected_daily_pnl`` so
  hypothetical profits are never reported as realized gains or used to mask an
  existing daily loss-limit breach.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Sequence

from app.risk.engine import RiskEngine
from app.risk.integration import OpportunityType, evaluate_opportunity
from app.risk.models import RiskContext
from app.risk.policy import RiskPolicy
from app.risk.portfolio_models import (
    CandidateOrdering,
    PortfolioCandidateResult,
    PortfolioRiskResult,
    PortfolioRiskState,
)
from app.strategies.opportunity import CrossExchangeOpportunity, TriangularOpportunity

_SUPPORTED_ORDERINGS = frozenset({"input", "net-profit-desc", "net-return-desc"})


def _is_finite_decimal(value: object) -> bool:
    return isinstance(value, Decimal) and value.is_finite()


def _extract_currency_and_notional(
    opportunity: OpportunityType,
) -> tuple[str, Decimal | None]:
    if isinstance(opportunity, TriangularOpportunity):
        return opportunity.start_asset.strip().upper(), opportunity.initial_investment
    if isinstance(opportunity, CrossExchangeOpportunity):
        return opportunity.quote_currency.strip().upper(), opportunity.quote_amount_spent
    raise TypeError(
        f"Unsupported opportunity type: {type(opportunity).__name__}. "
        "Expected TriangularOpportunity or CrossExchangeOpportunity."
    )


def _sort_candidates(
    opportunities: Sequence[OpportunityType],
    ordering: CandidateOrdering,
) -> list[tuple[int, OpportunityType]]:
    indexed = list(enumerate(opportunities))
    if ordering == "input":
        return indexed
    if ordering == "net-profit-desc":
        return sorted(
            indexed,
            key=lambda pair: (
                _is_finite_decimal(pair[1].net_profit),
                pair[1].net_profit if _is_finite_decimal(pair[1].net_profit) else Decimal("0"),
                -pair[0],
            ),
            reverse=True,
        )
    if ordering == "net-return-desc":
        return sorted(
            indexed,
            key=lambda pair: (
                _is_finite_decimal(pair[1].net_return_percent),
                pair[1].net_return_percent
                if _is_finite_decimal(pair[1].net_return_percent)
                else Decimal("0"),
                -pair[0],
            ),
            reverse=True,
        )
    raise ValueError(
        f"Unsupported candidate ordering '{ordering}'. "
        f"Supported orderings: {sorted(_SUPPORTED_ORDERINGS)}."
    )


class PortfolioRiskEngine:
    """Deterministic sequential portfolio-level risk screener."""

    def __init__(
        self,
        risk_engine: RiskEngine,
        initial_context: RiskContext,
        *,
        policy: RiskPolicy | None = None,
    ) -> None:
        if policy is None:
            screening_policy = risk_engine.policy
        else:
            if policy != risk_engine.policy:
                differing_fields = [
                    field_name
                    for field_name in type(risk_engine.policy).model_fields
                    if getattr(policy, field_name) != getattr(risk_engine.policy, field_name)
                ]
                raise ValueError(
                    "Policy mismatch: portfolio screening policy override must exactly match "
                    "RiskEngine policy. Differing field(s): "
                    f"{', '.join(differing_fields)}."
                )
            screening_policy = risk_engine.policy

        if initial_context.currency != screening_policy.currency:
            raise ValueError(
                f"Currency mismatch: RiskContext currency '{initial_context.currency}' does not "
                f"match screening policy currency '{screening_policy.currency}'."
            )

        self._risk_engine = risk_engine
        self._initial_context = initial_context
        self._policy = screening_policy

    @property
    def policy(self) -> RiskPolicy:
        return self._policy

    @property
    def initial_context(self) -> RiskContext:
        return self._initial_context

    def evaluate_portfolio(
        self,
        opportunities: Sequence[OpportunityType],
        *,
        ordering: CandidateOrdering = "input",
        now: datetime | None = None,
    ) -> PortfolioRiskResult:
        """Screen ``opportunities`` sequentially against shared simulated risk capacity."""
        if ordering not in _SUPPORTED_ORDERINGS:
            raise ValueError(
                f"Unsupported candidate ordering '{ordering}'. "
                f"Supported orderings: {sorted(_SUPPORTED_ORDERINGS)}."
            )

        if now is None:
            eval_ts = datetime.now(timezone.utc)
        else:
            if not isinstance(now, datetime) or now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
                raise ValueError(
                    "Evaluation timestamp 'now' must be a timezone-aware datetime."
                )
            eval_ts = now.astimezone(timezone.utc)

        initial_state = PortfolioRiskState(
            initial_daily_pnl=self._initial_context.daily_pnl,
            current_daily_pnl=self._initial_context.daily_pnl,
            projected_daily_pnl=self._initial_context.daily_pnl,
            initial_open_exposure=self._initial_context.open_exposure,
            current_open_exposure=self._initial_context.open_exposure,
            currency=self._policy.currency,
            approved_count=0,
            rejected_count=0,
        )

        ordered_candidates = _sort_candidates(opportunities, ordering)
        current_exposure = self._initial_context.open_exposure
        realized_daily_pnl = self._initial_context.daily_pnl
        projected_daily_pnl = self._initial_context.daily_pnl
        approved_count = 0
        rejected_count = 0
        results: list[PortfolioCandidateResult] = []

        loss_threshold = -self._policy.max_daily_loss

        for original_index, opportunity in ordered_candidates:
            evaluated = evaluate_opportunity(
                opportunity,
                self._risk_engine,
                self._initial_context,
                now=eval_ts,
            )
            individual_assessment = evaluated.risk_assessment
            opp_currency, proposed_notional = _extract_currency_and_notional(opportunity)
            net_profit = opportunity.net_profit
            valid_notional = _is_finite_decimal(proposed_notional) and proposed_notional > Decimal("0")  # type: ignore[operator]
            safe_notional = proposed_notional if _is_finite_decimal(proposed_notional) else None

            portfolio_reasons: list[str] = []

            if not individual_assessment.approved:
                # Retain individual rejection and do not consume portfolio capacity.
                portfolio_approved = False
                rejected_count += 1
            else:
                if opp_currency != self._policy.currency:
                    portfolio_reasons.append(
                        f"PORTFOLIO_CURRENCY_MISMATCH: Opportunity currency '{opp_currency}' "
                        f"does not match portfolio currency '{self._policy.currency}'."
                    )

                # Use realized daily P&L so projected profit never conceals a loss-limit breach.
                if realized_daily_pnl <= loss_threshold:
                    portfolio_reasons.append(
                        f"PORTFOLIO_DAILY_LOSS_LIMIT_REACHED: Realized daily P&L "
                        f"{realized_daily_pnl} {self._policy.currency} has reached or exceeded "
                        f"limit {loss_threshold} {self._policy.currency}."
                    )

                if not valid_notional:
                    portfolio_reasons.append(
                        f"PORTFOLIO_INVALID_NOTIONAL: Proposed notional {proposed_notional!r} "
                        "is missing, non-finite, or non-positive."
                    )

                if not _is_finite_decimal(net_profit):
                    portfolio_reasons.append(
                        f"PORTFOLIO_INVALID_PROFIT: net_profit {net_profit!r} is missing or non-finite."
                    )

                if valid_notional:
                    new_exposure = current_exposure + proposed_notional  # type: ignore[operator]
                    if new_exposure > self._policy.max_open_exposure:
                        portfolio_reasons.append(
                            f"PORTFOLIO_EXPOSURE_LIMIT_EXCEEDED: Projected exposure {new_exposure} "
                            f"{self._policy.currency} (current {current_exposure} + proposed "
                            f"{proposed_notional}) exceeds limit {self._policy.max_open_exposure} "
                            f"{self._policy.currency}."
                        )

                if portfolio_reasons:
                    portfolio_approved = False
                    rejected_count += 1
                else:
                    portfolio_approved = True
                    approved_count += 1
                    current_exposure = current_exposure + proposed_notional  # type: ignore[operator]
                    projected_daily_pnl = projected_daily_pnl + net_profit  # type: ignore[operator]

            results.append(
                PortfolioCandidateResult(
                    original_index=original_index,
                    opportunity=opportunity,
                    risk_assessment=individual_assessment,
                    portfolio_approved=portfolio_approved,
                    portfolio_status="approved" if portfolio_approved else "rejected",
                    portfolio_rejection_reasons=tuple(portfolio_reasons),
                    proposed_notional=safe_notional,
                    exposure_after_decision=current_exposure,
                    projected_daily_pnl_after_decision=projected_daily_pnl,
                )
            )

        final_state = PortfolioRiskState(
            initial_daily_pnl=self._initial_context.daily_pnl,
            current_daily_pnl=realized_daily_pnl,
            projected_daily_pnl=projected_daily_pnl,
            initial_open_exposure=self._initial_context.open_exposure,
            current_open_exposure=current_exposure,
            currency=self._policy.currency,
            approved_count=approved_count,
            rejected_count=rejected_count,
        )

        return PortfolioRiskResult(
            evaluated_opportunities=tuple(results),
            initial_state=initial_state,
            final_state=final_state,
            total_candidates=len(results),
            approved_count=approved_count,
            rejected_count=rejected_count,
            candidate_ordering=ordering,
            screening_timestamp=eval_ts,
            screening_policy=self._policy,
        )
