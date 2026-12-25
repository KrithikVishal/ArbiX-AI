"""Deterministic offline tests for Milestone 6.0 PaperTradingEngine interface."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from app.risk.engine import RiskEngine
from app.risk.integration import evaluate_opportunity
from app.risk.models import RiskAssessment, RiskContext
from app.risk.policy import RiskPolicy
from app.risk.portfolio import PortfolioRiskEngine
from app.strategies.opportunity import TriangularOpportunity
from app.trading.config import PaperTradingConfig
from app.trading.engine import PaperExecutionRequest, PaperTradingEngine
from app.trading.exceptions import (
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

    def test_accepts_approved_inputs_without_mutation_or_execution(self) -> None:
        opp = _tri()
        opp_before = opp.model_dump()
        evaluated = evaluate_opportunity(opp, RiskEngine(_policy()), _context(), now=_now())
        assessment_before = evaluated.risk_assessment.model_dump()

        engine = PaperTradingEngine(_enabled_config(), evaluated)
        assert engine.risk_assessment == evaluated.risk_assessment
        assert engine.market_snapshot is None
        assert engine.portfolio_account is None
        assert opp.model_dump() == opp_before
        assert evaluated.risk_assessment.model_dump() == assessment_before

        request = PaperExecutionRequest(
            opportunity_id="opp-1",
            risk_decision=evaluated,
            requested_at=_now(),
        )
        with pytest.raises(NotImplementedError, match="Milestone 6.1"):
            engine.build_orders(request)
        with pytest.raises(NotImplementedError, match="Milestone 6.1"):
            engine.execute(request)
        with pytest.raises(NotImplementedError, match="Milestone 6.1"):
            engine.summarize(())

    def test_accepts_approved_portfolio_result(self) -> None:
        opp = _tri(initial_investment=Decimal("600"))
        portfolio_engine = PortfolioRiskEngine(RiskEngine(_policy()), _context())
        result = portfolio_engine.evaluate_portfolio([opp], now=_now())
        assert result.approved_count == 1
        engine = PaperTradingEngine(_enabled_config(), result)
        assert engine.risk_decision == result
        assert engine.risk_assessment is None
