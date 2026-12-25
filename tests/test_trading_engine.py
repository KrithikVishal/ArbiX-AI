"""Deterministic offline tests for Milestone 6.0–6.1 PaperTradingEngine."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.integration import evaluate_opportunity
from app.risk.models import RiskAssessment, RiskContext
from app.risk.policy import RiskPolicy
from app.risk.portfolio import PortfolioRiskEngine
from app.strategies.opportunity import CrossExchangeOpportunity, TriangularOpportunity
from app.trading.config import PaperTradingConfig
from app.trading.engine import PaperExecutionRequest, PaperTradingEngine
from app.trading.exceptions import (
    ExecutionValidationError,
    InvalidExecutionRequestError,
    PaperTradingDisabledError,
    RiskApprovalRequiredError,
)


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _enabled_config(**overrides: object) -> PaperTradingConfig:
    data: dict[str, object] = {
        "enabled": True,
        "starting_balance": Decimal("2000"),
        "base_currency": "USDT",
        "fee_mode": "exchange_configured",
        "slippage_mode": "order_book_only",
        "max_execution_slippage_percent": Decimal("1.0"),
        "allow_partial_fills": False,
        "simulation_seed": 7,
    }
    data.update(overrides)
    return PaperTradingConfig(**data)  # type: ignore[arg-type]


def _policy(**overrides: object) -> RiskPolicy:
    data: dict[str, object] = {
        "currency": "USDT",
        "max_trade_notional": Decimal("1000"),
        "max_daily_loss": Decimal("50"),
        "max_open_exposure": Decimal("1000"),
        "min_net_profit": Decimal("5"),
        "min_net_return_percent": Decimal("0.50"),
    }
    data.update(overrides)
    return RiskPolicy(**data)  # type: ignore[arg-type]


def _context(**overrides: object) -> RiskContext:
    data: dict[str, object] = {
        "currency": "USDT",
        "daily_pnl": Decimal("0"),
        "open_exposure": Decimal("0"),
    }
    data.update(overrides)
    return RiskContext(**data)  # type: ignore[arg-type]


def _tri(**overrides: object) -> TriangularOpportunity:
    data: dict[str, object] = {
        "exchange": "binance",
        "cycle": ("BTC/USDT", "ETH/BTC", "ETH/USDT"),
        "path": "USDT -> BTC -> ETH -> USDT",
        "start_asset": "USDT",
        "initial_investment": Decimal("600"),
        "final_balance": Decimal("612"),
        "total_portfolio_value": Decimal("612"),
        "residual_valuation_status": "complete",
        "net_profit": Decimal("12"),
        "net_return_percent": Decimal("2.00"),
        "is_mathematically_profitable": True,
        "is_profitable": True,
        "constraints_status": "passed",
        "execution_eligibility": "eligible",
        "detection_timestamp": _now(),
    }
    data.update(overrides)
    return TriangularOpportunity(**data)  # type: ignore[arg-type]


def _cross(**overrides: object) -> CrossExchangeOpportunity:
    data: dict[str, object] = {
        "symbol": "BTC/USDT",
        "base_currency": "BTC",
        "quote_currency": "USDT",
        "buy_exchange": "binance",
        "sell_exchange": "kraken",
        "requested_quote_amount": Decimal("600"),
        "quote_amount_spent": Decimal("600"),
        "gross_base_quantity": Decimal("0.01"),
        "net_base_quantity": Decimal("0.00999"),
        "sell_base_quantity": Decimal("0.00999"),
        "net_profit": Decimal("15"),
        "net_return_percent": Decimal("2.50"),
        "data_freshness_status": "fresh",
        "constraints_status": "passed",
        "capital_availability_status": "available",
        "is_mathematically_profitable": True,
        "execution_eligibility": "eligible",
        "detection_timestamp": _now(),
    }
    data.update(overrides)
    return CrossExchangeOpportunity(**data)  # type: ignore[arg-type]


def _book(exchange: str, symbol: str = "BTC/USDT") -> OrderBookSnapshot:
    if exchange == "kraken":
        bid, ask = Decimal("61500"), Decimal("61600")
    else:
        bid, ask = Decimal("59900"), Decimal("60000")
    return OrderBookSnapshot(
        exchange=exchange,
        symbol=symbol,
        bids=(OrderBookLevel(price=bid, quantity=Decimal("1.0")),),
        asks=(OrderBookLevel(price=ask, quantity=Decimal("1.0")),),
        timestamp=_now(),
    )


def _approved_assessment() -> RiskAssessment:
    return RiskAssessment(
        approved=True,
        risk_status="approved",
        rejection_reasons=(),
        currency="USDT",
        evaluated_notional=Decimal("600"),
        evaluated_net_profit=Decimal("12"),
        evaluated_net_return_percent=Decimal("2.00"),
        evaluation_timestamp=_now(),
    )


def _rejected_assessment() -> RiskAssessment:
    return RiskAssessment(
        approved=False,
        risk_status="rejected",
        rejection_reasons=("EXCEEDS_MAX_TRADE_NOTIONAL",),
        currency="USDT",
        evaluated_notional=Decimal("1500"),
        evaluated_net_profit=Decimal("12"),
        evaluated_net_return_percent=Decimal("0.80"),
        evaluation_timestamp=_now(),
    )


class TestPaperTradingEngineGates:
    def test_rejects_disabled_paper_trading(self) -> None:
        with pytest.raises(PaperTradingDisabledError):
            PaperTradingEngine(PaperTradingConfig(), _approved_assessment())

    def test_rejects_non_config_argument(self) -> None:
        with pytest.raises(InvalidExecutionRequestError):
            PaperTradingEngine({"enabled": True}, _approved_assessment())  # type: ignore[arg-type]

    def test_rejects_missing_risk_approval(self) -> None:
        with pytest.raises(RiskApprovalRequiredError):
            PaperTradingEngine(_enabled_config(), None)  # type: ignore[arg-type]

    def test_rejects_rejected_risk_assessment(self) -> None:
        with pytest.raises(RiskApprovalRequiredError, match="EXCEEDS_MAX_TRADE_NOTIONAL"):
            PaperTradingEngine(_enabled_config(), _rejected_assessment())

    def test_rejects_individually_rejected_evaluated_opportunity(self) -> None:
        opp = _tri(initial_investment=Decimal("1500"))
        evaluated = evaluate_opportunity(opp, RiskEngine(_policy()), _context(), now=_now())
        assert evaluated.risk_assessment.approved is False
        with pytest.raises(RiskApprovalRequiredError):
            PaperTradingEngine(_enabled_config(), evaluated)

    def test_rejects_portfolio_rejected_candidate_even_when_individually_approved(self) -> None:
        opp1 = _tri(initial_investment=Decimal("600"))
        opp2 = _tri(initial_investment=Decimal("600"))
        portfolio_engine = PortfolioRiskEngine(RiskEngine(_policy()), _context())
        result = portfolio_engine.evaluate_portfolio([opp1, opp2], now=_now())
        second = result.evaluated_opportunities[1]
        assert second.risk_assessment.approved is True
        assert second.portfolio_approved is False
        with pytest.raises(RiskApprovalRequiredError, match="PORTFOLIO_EXPOSURE_LIMIT_EXCEEDED"):
            PaperTradingEngine(_enabled_config(), second)

    def test_rejects_portfolio_result_with_no_approved_candidates(self) -> None:
        opp = _tri(initial_investment=Decimal("1500"))
        portfolio_engine = PortfolioRiskEngine(RiskEngine(_policy()), _context())
        result = portfolio_engine.evaluate_portfolio([opp], now=_now())
        assert result.approved_count == 0
        with pytest.raises(RiskApprovalRequiredError):
            PaperTradingEngine(_enabled_config(), result)

    def test_accepts_approved_portfolio_result(self) -> None:
        opp = _tri(initial_investment=Decimal("600"))
        portfolio_engine = PortfolioRiskEngine(RiskEngine(_policy()), _context())
        result = portfolio_engine.evaluate_portfolio([opp], now=_now())
        assert result.approved_count == 1
        engine = PaperTradingEngine(_enabled_config(), result)
        assert engine.risk_decision == result
        assert engine.risk_assessment is None


class TestPaperTradingEngineExecution:
    def test_executes_approved_cross_exchange_opportunity_deterministically(self) -> None:
        opp = _cross()
        opp_before = opp.model_dump()
        evaluated = evaluate_opportunity(opp, RiskEngine(_policy()), _context(), now=_now())
        assessment_before = evaluated.risk_assessment.model_dump()
        books = [_book("binance"), _book("kraken")]
        books_before = [b.model_dump() for b in books]
        schedule = FeeSchedule(
            exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.002")}
        )
        engine = PaperTradingEngine(
            _enabled_config(),
            evaluated,
            market_snapshot=books,
            fee_schedule=schedule,
        )
        req = PaperExecutionRequest(
            opportunity_id="x-1",
            risk_decision=evaluated,
            requested_at=_now(),
        )

        exec1 = engine.execute(req, executed_at=_now())
        exec2 = engine.execute(req, executed_at=_now())

        assert exec1 == exec2
        assert exec1.status == "completed"
        assert len(exec1.orders) == 2
        assert len(exec1.fills) == 2
        assert exec1.fills[0].fee_currency == "BTC"
        assert exec1.fills[1].fee_currency == "USDT"
        assert opp.model_dump() == opp_before
        assert evaluated.risk_assessment.model_dump() == assessment_before
        assert [b.model_dump() for b in books] == books_before

        summary = engine.summarize((exec1,))
        assert summary.execution_count == 1
        assert summary.completed_count == 1
        assert summary.total_filled_quantity == Decimal("0.01999")
        assert summary.total_fees_by_currency["BTC"] == Decimal("0.00001")
        assert "USDT" in summary.total_fees_by_currency
        assert "USDT" in summary.total_notional_by_quote_currency

    def test_execute_rejects_missing_order_books_and_unapproved_request(self) -> None:
        opp = _cross()
        evaluated = evaluate_opportunity(opp, RiskEngine(_policy()), _context(), now=_now())
        engine = PaperTradingEngine(_enabled_config(), evaluated)
        req = PaperExecutionRequest(
            opportunity_id="x-2",
            risk_decision=evaluated,
            requested_at=_now(),
        )
        with pytest.raises(InvalidExecutionRequestError, match="order_books"):
            engine.execute(req, executed_at=_now())

        bad_req = PaperExecutionRequest(
            opportunity_id="x-3",
            risk_decision=_rejected_assessment(),
            requested_at=_now(),
        )
        with pytest.raises(RiskApprovalRequiredError):
            engine.execute(bad_req, order_books=[_book("binance"), _book("kraken")])

    def test_execute_handles_failed_leg_without_invalid_execution_state(self) -> None:
        opp = _cross()
        evaluated = evaluate_opportunity(opp, RiskEngine(_policy()), _context(), now=_now())
        # Missing kraken book causes second leg to be rejected -> failed execution
        schedule = FeeSchedule(
            exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.002")}
        )
        engine = PaperTradingEngine(
            _enabled_config(),
            evaluated,
            market_snapshot=[_book("binance")],
            fee_schedule=schedule,
        )
        req = PaperExecutionRequest(
            opportunity_id="x-fail",
            risk_decision=evaluated,
            requested_at=_now(),
        )
        execution = engine.execute(req, executed_at=_now())
        assert execution.status == "failed"
        assert execution.orders[0].status == "filled"
        assert execution.orders[1].status == "rejected"
        assert any("MISSING_ORDER_BOOK" in r for r in execution.failure_reasons)

    def test_summarize_rejects_invalid_input(self) -> None:
        engine = PaperTradingEngine(_enabled_config(), _approved_assessment())
        with pytest.raises(ExecutionValidationError):
            engine.summarize("not-a-sequence")  # type: ignore[arg-type]
