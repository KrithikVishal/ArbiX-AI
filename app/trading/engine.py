"""Offline paper-trading execution engine for ArbiX AI (Milestone 6.1).

Orchestrates deterministic simulated market-order execution against validated
order-book snapshots using an isolated in-memory ``LiquidityLedger`` per run.

Scope boundary:
    - Execution simulation only (orders, fills, fees, slippage, summary).
    - No starting-balance allocation, inventory accounting, position tracking,
      realized P&L, database persistence, or live exchange calls.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Mapping, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.data.models import OrderBookSnapshot, _normalize_utc_timestamp
from app.data.validator import MarketDataValidator
from app.risk.fees import FeeSchedule
from app.risk.integration import EvaluatedOpportunity
from app.risk.models import RiskAssessment
from app.risk.portfolio_models import PortfolioCandidateResult, PortfolioRiskResult
from app.strategies.opportunity import CrossExchangeOpportunity, TriangularOpportunity
from app.trading.config import PaperTradingConfig
from app.trading.exceptions import (
    ExecutionValidationError,
    InvalidExecutionRequestError,
    PaperTradingDisabledError,
    RiskApprovalRequiredError,
)
from app.trading.fees import ExecutionFeeCalculator, parse_spot_symbol
from app.trading.matcher import LiquidityLedger, OrderBookMatcher
from app.trading.models import ExecutionSummary, PaperExecution, PaperFill, PaperOrder
from app.trading.portfolio import PortfolioLedger, PortfolioState, PortfolioSummary

RiskDecisionInput = Union[
    RiskAssessment,
    EvaluatedOpportunity,
    PortfolioCandidateResult,
    PortfolioRiskResult,
]

OrderBookInput = Union[
    Sequence[OrderBookSnapshot],
    Mapping[tuple[str, str], OrderBookSnapshot],
]


class PaperExecutionRequest(BaseModel):
    """Typed, immutable request passed to ``PaperTradingEngine`` execution methods."""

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


def _extract_opportunity(
    risk_decision: RiskDecisionInput,
) -> CrossExchangeOpportunity | TriangularOpportunity | None:
    if isinstance(risk_decision, (EvaluatedOpportunity, PortfolioCandidateResult)):
        return risk_decision.opportunity
    return None


class PaperTradingEngine:
    """Offline paper-trading execution engine (Milestone 6.1).

    Construction enforces two mandatory safety gates:
    1. ``config.enabled`` must be explicitly ``True``.
    2. ``risk_decision`` must represent an approved individual risk evaluation
       or portfolio screening decision.

    All executions are deterministic, strictly offline, and use isolated
    ``LiquidityLedger`` instances so input snapshots, opportunities, and risk
    assessments are never mutated.
    """

    def __init__(
        self,
        config: PaperTradingConfig,
        risk_decision: RiskDecisionInput,
        *,
        market_snapshot: OrderBookInput | None = None,
        portfolio_account: object | None = None,
        portfolio_ledger: PortfolioLedger | None = None,
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate: Decimal | None = None,
        fixed_adverse_slippage_percent: Decimal | None = None,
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
        if portfolio_ledger is not None and not isinstance(portfolio_ledger, PortfolioLedger):
            raise InvalidExecutionRequestError(
                f"portfolio_ledger must be a PortfolioLedger instance, got {type(portfolio_ledger).__name__}."
            )

        approved_assessment = _extract_approved_assessment(risk_decision)

        self._config = config
        self._risk_decision = risk_decision
        self._risk_assessment = approved_assessment
        self._market_snapshot = market_snapshot
        self._portfolio_account = portfolio_account
        self._portfolio_ledger = portfolio_ledger
        self._fee_schedule = fee_schedule
        self._fixed_fee_rate = (
            fixed_fee_rate if fixed_fee_rate is not None else config.fixed_fee_rate
        )
        self._fixed_adverse_slippage_percent = (
            fixed_adverse_slippage_percent
            if fixed_adverse_slippage_percent is not None
            else config.fixed_adverse_slippage_percent
        )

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
    def market_snapshot(self) -> OrderBookInput | None:
        """Optional offline order-book snapshot mapping or sequence."""
        return self._market_snapshot

    @property
    def portfolio_account(self) -> object | None:
        """Optional legacy placeholder property."""
        return self._portfolio_account

    @property
    def portfolio_ledger(self) -> PortfolioLedger | None:
        """Optional PortfolioLedger for reservation, settlement, P&L, and reconciliation."""
        return self._portfolio_ledger

    def _build_matcher(self) -> OrderBookMatcher:
        fee_calc = ExecutionFeeCalculator(
            self._config.fee_mode,
            fee_schedule=self._fee_schedule,
            fixed_fee_rate=self._fixed_fee_rate,
        )
        return OrderBookMatcher(
            self._config,
            fee_calc,
            fixed_adverse_slippage_percent=self._fixed_adverse_slippage_percent,
        )

    def build_orders(self, request: PaperExecutionRequest) -> tuple[PaperOrder, ...]:
        """Translate an approved execution request into deterministic ``PaperOrder`` records."""
        if not isinstance(request, PaperExecutionRequest):
            raise InvalidExecutionRequestError(
                f"request must be a PaperExecutionRequest, got {type(request).__name__}."
            )
        _extract_approved_assessment(request.risk_decision)

        opportunity = _extract_opportunity(request.risk_decision)
        if opportunity is None:
            raise InvalidExecutionRequestError(
                "build_orders requires an EvaluatedOpportunity or PortfolioCandidateResult "
                "containing concrete opportunity legs."
            )

        ts = request.requested_at
        if isinstance(opportunity, CrossExchangeOpportunity):
            buy_qty = opportunity.gross_base_quantity
            sell_qty = opportunity.sell_base_quantity or opportunity.net_base_quantity
            if buy_qty is None or buy_qty <= Decimal("0"):
                raise InvalidExecutionRequestError(
                    "CrossExchangeOpportunity lacks a positive gross_base_quantity."
                )
            if sell_qty is None or sell_qty <= Decimal("0"):
                raise InvalidExecutionRequestError(
                    "CrossExchangeOpportunity lacks a positive sell_base_quantity/net_base_quantity."
                )
            return (
                PaperOrder(
                    order_id=f"{request.opportunity_id}-leg-1",
                    opportunity_id=request.opportunity_id,
                    exchange_id=opportunity.buy_exchange,
                    symbol=opportunity.symbol,
                    side="buy",
                    order_type="market",
                    requested_quantity=buy_qty,
                    status="pending",
                    created_at=ts,
                    updated_at=ts,
                ),
                PaperOrder(
                    order_id=f"{request.opportunity_id}-leg-2",
                    opportunity_id=request.opportunity_id,
                    exchange_id=opportunity.sell_exchange,
                    symbol=opportunity.symbol,
                    side="sell",
                    order_type="market",
                    requested_quantity=sell_qty,
                    status="pending",
                    created_at=ts,
                    updated_at=ts,
                ),
            )

        # TriangularOpportunity
        if not opportunity.legs:
            raise InvalidExecutionRequestError(
                "TriangularOpportunity contains no conversion legs to build orders from."
            )
        orders: list[PaperOrder] = []
        for idx, leg in enumerate(opportunity.legs, start=1):
            base, _quote = parse_spot_symbol(leg.symbol)
            if leg.input_asset.upper() == base:
                side = "sell"
                qty = leg.executed_input_amount
            else:
                side = "buy"
                qty = leg.gross_output_amount
            if qty <= Decimal("0"):
                raise InvalidExecutionRequestError(
                    f"Triangular leg {idx} ({leg.symbol}) has non-positive quantity {qty}."
                )
            orders.append(
                PaperOrder(
                    order_id=f"{request.opportunity_id}-leg-{idx}",
                    opportunity_id=request.opportunity_id,
                    exchange_id=opportunity.exchange,
                    symbol=leg.symbol,
                    side=side,
                    order_type="market",
                    requested_quantity=qty,
                    status="pending",
                    created_at=ts,
                    updated_at=ts,
                )
            )
        return tuple(orders)

    def execute(
        self,
        request: PaperExecutionRequest,
        *,
        order_books: OrderBookInput | None = None,
        orders: Sequence[PaperOrder] | None = None,
        execution_id: str | None = None,
        executed_at: datetime | None = None,
    ) -> PaperExecution:
        """Simulate offline order-book execution for an approved request."""
        if not self._config.enabled:
            raise PaperTradingDisabledError("Paper trading is disabled.")
        if not isinstance(request, PaperExecutionRequest):
            raise InvalidExecutionRequestError(
                f"request must be a PaperExecutionRequest, got {type(request).__name__}."
            )

        assessment = _extract_approved_assessment(request.risk_decision)
        if assessment is None:
            raise InvalidExecutionRequestError(
                "execute requires a single approved opportunity decision "
                "(EvaluatedOpportunity or PortfolioCandidateResult)."
            )

        opportunity = _extract_opportunity(request.risk_decision)
        if opportunity is None:
            raise InvalidExecutionRequestError(
                "execute requires a concrete approved opportunity "
                "(EvaluatedOpportunity or PortfolioCandidateResult); "
                "a generic RiskAssessment alone cannot authorize execution orders."
            )

        exec_ts = (
            _normalize_utc_timestamp(executed_at)
            if executed_at is not None
            else request.requested_at
        )
        if exec_ts < request.requested_at:
            raise InvalidExecutionRequestError(
                f"executed_at ({exec_ts.isoformat()}) cannot precede "
                f"request.requested_at ({request.requested_at.isoformat()})."
            )

        books = order_books if order_books is not None else self._market_snapshot
        if books is None:
            raise InvalidExecutionRequestError(
                "order_books must be provided to execute() or configured on PaperTradingEngine."
            )

        expected_orders = self.build_orders(request)
        if not expected_orders:
            raise InvalidExecutionRequestError("At least one order is required to execute.")

        if orders is None:
            target_orders = expected_orders
        else:
            supplied_orders = tuple(orders)
            if len(supplied_orders) != len(expected_orders):
                raise InvalidExecutionRequestError(
                    f"ORDER_BINDING_MISMATCH: expected {len(expected_orders)} order(s) "
                    f"for approved opportunity '{request.opportunity_id}', "
                    f"got {len(supplied_orders)}."
                )

            seen_order_ids: set[str] = set()
            validated_orders: list[PaperOrder] = []
            for idx, (supplied, expected) in enumerate(
                zip(supplied_orders, expected_orders), start=1
            ):
                if not isinstance(supplied, PaperOrder):
                    raise InvalidExecutionRequestError(
                        f"Expected PaperOrder at leg {idx}, got {type(supplied).__name__}."
                    )
                if supplied.order_id in seen_order_ids:
                    raise InvalidExecutionRequestError(
                        f"Duplicate order_id '{supplied.order_id}' in execution request."
                    )
                if supplied.opportunity_id != expected.opportunity_id:
                    raise InvalidExecutionRequestError(
                        f"ORDER_BINDING_MISMATCH at leg {idx}: opportunity_id "
                        f"'{supplied.opportunity_id}' != '{expected.opportunity_id}'."
                    )
                if supplied.exchange_id != expected.exchange_id:
                    raise InvalidExecutionRequestError(
                        f"ORDER_BINDING_MISMATCH at leg {idx}: exchange_id "
                        f"'{supplied.exchange_id}' != '{expected.exchange_id}'."
                    )
                if supplied.symbol != expected.symbol:
                    raise InvalidExecutionRequestError(
                        f"ORDER_BINDING_MISMATCH at leg {idx}: symbol "
                        f"'{supplied.symbol}' != '{expected.symbol}'."
                    )
                if supplied.side != expected.side:
                    raise InvalidExecutionRequestError(
                        f"ORDER_BINDING_MISMATCH at leg {idx}: side "
                        f"'{supplied.side}' != '{expected.side}'."
                    )
                if supplied.order_type != expected.order_type:
                    raise InvalidExecutionRequestError(
                        f"ORDER_BINDING_MISMATCH at leg {idx}: order_type "
                        f"'{supplied.order_type}' != '{expected.order_type}'."
                    )
                if supplied.requested_quantity != expected.requested_quantity:
                    raise InvalidExecutionRequestError(
                        f"ORDER_BINDING_MISMATCH at leg {idx}: requested_quantity "
                        f"({supplied.requested_quantity}) != ({expected.requested_quantity})."
                    )
                if supplied.status != "pending":
                    raise InvalidExecutionRequestError(
                        f"ORDER_BINDING_MISMATCH at leg {idx}: supplied order "
                        f"'{supplied.order_id}' must be 'pending', got '{supplied.status}'."
                    )
                if supplied.created_at < request.requested_at:
                    raise InvalidExecutionRequestError(
                        f"Order '{supplied.order_id}' created_at cannot precede request.requested_at."
                    )
                seen_order_ids.add(supplied.order_id)
                validated_orders.append(supplied)
            target_orders = tuple(validated_orders)

        validator = MarketDataValidator(
            max_age_seconds=self._config.max_order_book_age_seconds
        )
        # Fresh, isolated liquidity ledger per execute() call.
        ledger = LiquidityLedger(books, validator=validator, now=exec_ts)
        fee_calc = ExecutionFeeCalculator(
            self._config.fee_mode,
            fee_schedule=self._fee_schedule,
            fixed_fee_rate=self._fixed_fee_rate,
        )
        matcher = OrderBookMatcher(
            self._config,
            fee_calc,
            fixed_adverse_slippage_percent=self._fixed_adverse_slippage_percent,
        )

        exec_id = (
            execution_id.strip()
            if isinstance(execution_id, str) and execution_id.strip()
            else f"exec-{request.opportunity_id}"
        )

        active_portfolio = self._portfolio_ledger
        reserved_order_ids: list[str] = []
        if active_portfolio is not None:
            slippage_buffer = self._config.max_execution_slippage_percent
            try:
                for order in target_orders:
                    if not ledger.has_book(order.exchange_id, order.symbol):
                        raise ExecutionValidationError(
                            f"MISSING_ORDER_BOOK: no snapshot for {order.exchange_id} {order.symbol}."
                        )
                    side_levels = ledger.get_side_snapshot(
                        order.exchange_id, order.symbol, order.side
                    )
                    exec_levels = [lvl for lvl in side_levels if lvl[1] > Decimal("0")]
                    if not exec_levels:
                        raise ExecutionValidationError(
                            f"INSUFFICIENT_LIQUIDITY: no remaining {order.side} liquidity for "
                            f"{order.exchange_id} {order.symbol}."
                        )
                    est_price = exec_levels[0][0]
                    fee_rate = fee_calc.resolve_fee_rate(order.exchange_id)
                    active_portfolio.reserve_for_order(
                        order,
                        estimated_price=est_price,
                        fee_rate=fee_rate,
                        slippage_buffer_percent=slippage_buffer,
                        execution_id=exec_id,
                        timestamp=exec_ts,
                    )
                    reserved_order_ids.append(order.order_id)
            except Exception:
                for rid in reserved_order_ids:
                    active_portfolio.release_reservation(
                        rid, execution_id=exec_id, timestamp=exec_ts
                    )
                raise

        resulting_orders: list[PaperOrder] = []
        all_fills: list[PaperFill] = []
        failure_reasons: list[str] = []

        for order in target_orders:
            match = matcher.match_order(order, ledger, executed_at=exec_ts)
            resulting_orders.append(match.order)
            all_fills.extend(match.fills)
            if match.failure_reason:
                failure_reasons.append(match.failure_reason)

        statuses = [o.status for o in resulting_orders]
        if all(s == "filled" for s in statuses):
            exec_status = "completed"
            completed_at: datetime | None = exec_ts
            exec_failures: tuple[str, ...] = ()
        elif any(s == "partially_filled" for s in statuses) and not failure_reasons:
            exec_status = "partially_executed"
            completed_at = None
            exec_failures = ()
        else:
            # Terminal failure: convert any lingering active orders to cancelled
            # so PaperExecution invariants hold cleanly without fabricating fills.
            final_orders: list[PaperOrder] = []
            for order in resulting_orders:
                if order.status in ("pending", "partially_filled"):
                    final_orders.append(
                        order.model_copy(
                            update={"status": "cancelled", "updated_at": exec_ts}
                        )
                    )
                else:
                    final_orders.append(order)
            resulting_orders = final_orders
            exec_status = "failed"
            completed_at = exec_ts
            exec_failures = (
                tuple(failure_reasons)
                if failure_reasons
                else ("EXECUTION_INCOMPLETE",)
            )

        execution = PaperExecution(
            execution_id=exec_id,
            opportunity_id=request.opportunity_id,
            risk_assessment=assessment,
            orders=tuple(resulting_orders),
            fills=tuple(all_fills),
            status=exec_status,
            started_at=request.requested_at,
            completed_at=completed_at,
            failure_reasons=exec_failures,
        )

        if active_portfolio is not None:
            try:
                active_portfolio.settle_execution(execution, timestamp=exec_ts)
            except Exception:
                for rid in reserved_order_ids:
                    active_portfolio.release_reservation(
                        rid, execution_id=exec_id, timestamp=exec_ts
                    )
                raise

        return execution

    def execute_with_portfolio(
        self,
        request: PaperExecutionRequest,
        *,
        order_books: OrderBookInput | None = None,
        orders: Sequence[PaperOrder] | None = None,
        execution_id: str | None = None,
        executed_at: datetime | None = None,
    ) -> tuple[PaperExecution, PortfolioState]:
        """Execute an approved request and return ``(execution, updated_portfolio_state)``."""
        if self._portfolio_ledger is None:
            raise InvalidExecutionRequestError(
                "execute_with_portfolio requires a PortfolioLedger on PaperTradingEngine."
            )
        execution = self.execute(
            request,
            order_books=order_books,
            orders=orders,
            execution_id=execution_id,
            executed_at=executed_at,
        )
        return execution, self._portfolio_ledger.snapshot(now=execution.completed_at or execution.started_at)

    def get_portfolio_summary(
        self,
        *,
        valuation_books: Sequence[OrderBookSnapshot] | None = None,
        now: datetime | None = None,
    ) -> PortfolioSummary:
        """Return a deeply immutable ``PortfolioSummary`` for the attached ledger."""
        if self._portfolio_ledger is None:
            raise InvalidExecutionRequestError(
                "get_portfolio_summary requires a PortfolioLedger on PaperTradingEngine."
            )
        return self._portfolio_ledger.summarize(
            valuation_books=valuation_books,
            max_age_seconds=self._config.max_order_book_age_seconds,
            now=now,
        )

    def summarize(self, executions: Sequence[PaperExecution]) -> ExecutionSummary:
        """Aggregate paper execution records into a deeply immutable ``ExecutionSummary``.

        Reports execution counts, filled quantities, fees by currency, and
        executed notionals by quote currency. Does NOT report portfolio P&L or
        capital availability.
        """
        if isinstance(executions, (str, bytes)) or not isinstance(executions, Sequence):
            raise ExecutionValidationError(
                "executions must be a sequence of PaperExecution records."
            )

        completed = 0
        failed = 0
        partially_executed = 0
        total_filled = Decimal("0")
        fees_by_currency: dict[str, Decimal] = {}
        notional_by_quote: dict[str, Decimal] = {}

        for execution in executions:
            if not isinstance(execution, PaperExecution):
                raise ExecutionValidationError(
                    f"Expected PaperExecution, got {type(execution).__name__}."
                )
            if execution.status == "completed":
                completed += 1
            elif execution.status == "failed":
                failed += 1
            elif execution.status == "partially_executed":
                partially_executed += 1

            for fill in execution.fills:
                total_filled += fill.filled_quantity
                fee_ccy = fill.fee_currency.upper()
                fees_by_currency[fee_ccy] = (
                    fees_by_currency.get(fee_ccy, Decimal("0")) + fill.fee_amount
                )
                _base, quote = parse_spot_symbol(fill.symbol)
                notional = fill.filled_quantity * fill.fill_price
                notional_by_quote[quote] = (
                    notional_by_quote.get(quote, Decimal("0")) + notional
                )

        return ExecutionSummary(
            execution_count=len(executions),
            completed_count=completed,
            failed_count=failed,
            partially_executed_count=partially_executed,
            total_filled_quantity=total_filled,
            total_fees_by_currency=fees_by_currency,
            total_notional_by_quote_currency=notional_by_quote,
        )
