"""Deterministic pre-trade risk evaluator for ArbiX AI.

Evaluates ``TriangularOpportunity`` and ``CrossExchangeOpportunity`` instances
against an explicit ``RiskPolicy`` and current ``RiskContext`` without mutating
inputs, placing orders, or accessing any external systems.

Boundary behavior:
- ``max_trade_notional``: inclusive upper bound (``notional <= max_trade_notional`` allowed).
- ``max_open_exposure``: inclusive upper bound (``open_exposure + notional <= max_open_exposure`` allowed).
- ``max_daily_loss``: hard stop when ``daily_pnl <= -max_daily_loss`` (rejected at or beyond limit).
- ``min_net_profit``: inclusive lower bound (``net_profit >= min_net_profit`` allowed).
- ``min_net_return_percent``: inclusive lower bound (``net_return_percent >= min_net_return_percent`` allowed).
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Union

from app.risk.models import RiskAssessment, RiskContext
from app.risk.policy import RiskPolicy
from app.strategies.opportunity import CrossExchangeOpportunity, TriangularOpportunity

OpportunityType = Union[TriangularOpportunity, CrossExchangeOpportunity]


def _is_finite_decimal(value: object) -> bool:
    return isinstance(value, Decimal) and value.is_finite()


class RiskEngine:
    """Stateless, deterministic pre-trade risk evaluator."""

    def __init__(self, policy: RiskPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> RiskPolicy:
        return self._policy

    def evaluate(
        self,
        opportunity: OpportunityType,
        context: RiskContext,
        *,
        now: datetime | None = None,
    ) -> RiskAssessment:
        """Evaluate an arbitrage opportunity against the configured policy and context.

        Collects all simultaneous violations instead of stopping at the first failure.
        Never mutates ``opportunity`` or ``context``, and never treats missing values as zero.
        """
        if now is None:
            eval_ts = datetime.now(timezone.utc)
        else:
            if not isinstance(now, datetime) or now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
                raise ValueError(
                    "Evaluation timestamp 'now' must be a timezone-aware datetime."
                )
            eval_ts = now.astimezone(timezone.utc)

        reasons: list[str] = []

        if isinstance(opportunity, TriangularOpportunity):
            opp_currency = opportunity.start_asset.strip().upper()
            notional = opportunity.initial_investment
            if opportunity.residual_valuation_status != "complete":
                reasons.append(
                    f"RESIDUAL_VALUATION_INCOMPLETE: Residual valuation status is "
                    f"'{opportunity.residual_valuation_status}', expected 'complete'."
                )
        elif isinstance(opportunity, CrossExchangeOpportunity):
            opp_currency = opportunity.quote_currency.strip().upper()
            notional = opportunity.quote_amount_spent
            if opportunity.data_freshness_status != "fresh":
                reasons.append(
                    f"MARKET_DATA_NOT_FRESH: Market data freshness status is "
                    f"'{opportunity.data_freshness_status}', expected 'fresh'."
                )
            if opportunity.capital_availability_status != "available":
                reasons.append(
                    f"CAPITAL_NOT_AVAILABLE: Capital availability status is "
                    f"'{opportunity.capital_availability_status}', expected 'available'."
                )
        else:
            raise TypeError(
                f"Unsupported opportunity type: {type(opportunity).__name__}. "
                "Expected TriangularOpportunity or CrossExchangeOpportunity."
            )

        net_profit = opportunity.net_profit
        net_return_percent = opportunity.net_return_percent

        # Currency denomination checks.
        if context.currency != self._policy.currency:
            reasons.append(
                f"CURRENCY_MISMATCH: RiskContext currency '{context.currency}' does not match "
                f"RiskPolicy currency '{self._policy.currency}'."
            )
        if opp_currency != self._policy.currency:
            reasons.append(
                f"CURRENCY_MISMATCH: Opportunity currency '{opp_currency}' does not match "
                f"RiskPolicy currency '{self._policy.currency}'."
            )

        # Mathematical profitability & independent execution-state checks.
        if not opportunity.is_mathematically_profitable:
            reasons.append(
                "NOT_MATHEMATICALLY_PROFITABLE: Opportunity is not marked mathematically profitable."
            )
        if opportunity.constraints_status != "passed":
            reasons.append(
                f"CONSTRAINTS_NOT_PASSED: Constraints status is "
                f"'{opportunity.constraints_status}', expected 'passed'."
            )
        if opportunity.execution_eligibility != "eligible":
            reasons.append(
                f"EXECUTION_NOT_ELIGIBLE: Execution eligibility is "
                f"'{opportunity.execution_eligibility}', expected 'eligible'."
            )

        # Required financial inputs (missing values are NEVER treated as zero).
        valid_notional = _is_finite_decimal(notional) and notional > Decimal("0")  # type: ignore[operator]
        if not valid_notional:
            reasons.append(
                f"MISSING_OR_INVALID_NOTIONAL: Evaluated notional {notional!r} is missing, "
                "non-finite, or non-positive."
            )

        valid_net_profit = _is_finite_decimal(net_profit)
        if not valid_net_profit:
            reasons.append(
                f"MISSING_OR_INVALID_NET_PROFIT: net_profit {net_profit!r} is missing or non-finite."
            )

        valid_net_return = _is_finite_decimal(net_return_percent)
        if not valid_net_return:
            reasons.append(
                f"MISSING_OR_INVALID_NET_RETURN: net_return_percent {net_return_percent!r} "
                "is missing or non-finite."
            )

        # Minimum profit / return checks (inclusive lower bounds).
        if valid_net_profit and net_profit < self._policy.min_net_profit:  # type: ignore[operator]
            reasons.append(
                f"BELOW_MIN_NET_PROFIT: net_profit {net_profit} {self._policy.currency} "
                f"is below minimum {self._policy.min_net_profit} {self._policy.currency}."
            )

        if valid_net_return and net_return_percent < self._policy.min_net_return_percent:  # type: ignore[operator]
            reasons.append(
                f"BELOW_MIN_NET_RETURN_PERCENT: net_return_percent {net_return_percent}% "
                f"is below minimum {self._policy.min_net_return_percent}%."
            )

        # Trade notional & open exposure checks (inclusive upper bounds).
        if valid_notional and notional > self._policy.max_trade_notional:  # type: ignore[operator]
            reasons.append(
                f"EXCEEDS_MAX_TRADE_NOTIONAL: Notional {notional} {self._policy.currency} "
                f"exceeds limit {self._policy.max_trade_notional} {self._policy.currency}."
            )

        if valid_notional:
            projected_exposure = context.open_exposure + notional  # type: ignore[operator]
            if projected_exposure > self._policy.max_open_exposure:
                reasons.append(
                    f"EXCEEDS_MAX_OPEN_EXPOSURE: Projected exposure {projected_exposure} "
                    f"{self._policy.currency} (open {context.open_exposure} + proposed {notional}) "
                    f"exceeds limit {self._policy.max_open_exposure} {self._policy.currency}."
                )

        # Daily loss limit check (hard stop at or beyond -max_daily_loss).
        loss_threshold = -self._policy.max_daily_loss
        if context.daily_pnl <= loss_threshold:
            reasons.append(
                f"DAILY_LOSS_LIMIT_REACHED: Cumulative daily P&L {context.daily_pnl} "
                f"{self._policy.currency} has reached or exceeded loss limit "
                f"{loss_threshold} {self._policy.currency}."
            )

        approved = not reasons
        return RiskAssessment(
            approved=approved,
            risk_status="approved" if approved else "rejected",
            rejection_reasons=tuple(reasons),
            currency=self._policy.currency,
            evaluated_notional=notional if _is_finite_decimal(notional) else None,
            evaluated_net_profit=net_profit if valid_net_profit else None,
            evaluated_net_return_percent=net_return_percent if valid_net_return else None,
            evaluation_timestamp=eval_ts,
        )
