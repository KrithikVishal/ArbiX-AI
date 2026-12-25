"""Deterministic offline unit tests for pre-trade RiskEngine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.risk.engine import RiskEngine
from app.risk.models import RiskContext
from app.risk.policy import RiskPolicy
from app.strategies.opportunity import CrossExchangeOpportunity, TriangularOpportunity


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _policy(**overrides: object) -> RiskPolicy:
    data: dict[str, object] = {
        "currency": "USDT",
        "max_trade_notional": Decimal("1000"),
        "max_daily_loss": Decimal("50"),
        "max_open_exposure": Decimal("1500"),
        "min_net_profit": Decimal("5"),
        "min_net_return_percent": Decimal("0.50"),
    }
    data.update(overrides)
    return RiskPolicy(**data)  # type: ignore[arg-type]


def _context(**overrides: object) -> RiskContext:
    data: dict[str, object] = {
        "currency": "USDT",
        "daily_pnl": Decimal("0"),
        "open_exposure": Decimal("200"),
    }
    data.update(overrides)
    return RiskContext(**data)  # type: ignore[arg-type]


def _triangular_opp(**overrides: object) -> TriangularOpportunity:
    data: dict[str, object] = {
        "exchange": "binance",
        "cycle": ("BTC/USDT", "ETH/BTC", "ETH/USDT"),
        "path": "USDT -> BTC -> ETH -> USDT",
        "start_asset": "USDT",
        "initial_investment": Decimal("1000"),
        "final_balance": Decimal("1010"),
        "total_portfolio_value": Decimal("1010"),
        "residual_valuation_status": "complete",
        "net_profit": Decimal("10"),
        "net_return_percent": Decimal("1.00"),
        "is_mathematically_profitable": True,
        "is_profitable": True,
        "constraints_status": "passed",
        "execution_eligibility": "eligible",
        "detection_timestamp": _now(),
    }
    data.update(overrides)
    return TriangularOpportunity(**data)  # type: ignore[arg-type]


def _cross_opp(**overrides: object) -> CrossExchangeOpportunity:
    data: dict[str, object] = {
        "symbol": "BTC/USDT",
        "base_currency": "BTC",
        "quote_currency": "USDT",
        "buy_exchange": "binance",
        "sell_exchange": "kraken",
        "requested_quote_amount": Decimal("1000"),
        "quote_amount_spent": Decimal("1000"),
        "net_profit": Decimal("10"),
        "net_return_percent": Decimal("1.00"),
        "data_freshness_status": "fresh",
        "constraints_status": "passed",
        "capital_availability_status": "available",
        "is_mathematically_profitable": True,
        "execution_eligibility": "eligible",
        "detection_timestamp": _now(),
    }
    data.update(overrides)
    return CrossExchangeOpportunity(**data)  # type: ignore[arg-type]


class TestRiskEngineApprovalsAndBoundaries:
    def test_approves_eligible_triangular_and_cross_exchange_opportunities(self) -> None:
        engine = RiskEngine(_policy())
        ctx = _context()
        tri = _triangular_opp()
        cross = _cross_opp()
        tri_before = tri.model_dump()
        cross_before = cross.model_dump()
        ctx_before = ctx.model_dump()

        tri_res = engine.evaluate(tri, ctx, now=_now())
        cross_res = engine.evaluate(cross, ctx, now=_now())

        assert tri_res.approved is True
        assert tri_res.risk_status == "approved"
        assert tri_res.rejection_reasons == ()
        assert tri_res.evaluated_notional == Decimal("1000")
        assert tri_res.evaluated_net_profit == Decimal("10")
        assert tri_res.evaluated_net_return_percent == Decimal("1.00")

        assert cross_res.approved is True
        assert cross_res.risk_status == "approved"
        assert cross_res.rejection_reasons == ()

        # Inputs must remain completely unchanged.
        assert tri.model_dump() == tri_before
        assert cross.model_dump() == cross_before
        assert ctx.model_dump() == ctx_before

    def test_inclusive_boundaries_for_notional_exposure_profit_and_return(self) -> None:
        engine = RiskEngine(_policy())
        # Exactly at: notional==1000, open+notional==1500, profit==5, return==0.50%, daily_pnl==-49.99
        ctx = _context(daily_pnl=Decimal("-49.99"), open_exposure=Decimal("500"))
        opp = _triangular_opp(
            initial_investment=Decimal("1000"),
            net_profit=Decimal("5"),
            net_return_percent=Decimal("0.50"),
        )
        res = engine.evaluate(opp, ctx, now=_now())
        assert res.approved is True

    def test_daily_loss_limit_rejects_at_exact_boundary_and_beyond(self) -> None:
        engine = RiskEngine(_policy(max_daily_loss=Decimal("50")))
        opp = _triangular_opp()

        res_exact = engine.evaluate(opp, _context(daily_pnl=Decimal("-50")), now=_now())
        res_beyond = engine.evaluate(opp, _context(daily_pnl=Decimal("-50.01")), now=_now())

        assert res_exact.approved is False
        assert any("DAILY_LOSS_LIMIT_REACHED" in r for r in res_exact.rejection_reasons)
        assert res_beyond.approved is False
        assert any("DAILY_LOSS_LIMIT_REACHED" in r for r in res_beyond.rejection_reasons)

    def test_exceeds_max_trade_notional_and_open_exposure(self) -> None:
        engine = RiskEngine(
            _policy(max_trade_notional=Decimal("1000"), max_open_exposure=Decimal("1200"))
        )
        opp = _cross_opp(quote_amount_spent=Decimal("1000.01"))
        res = engine.evaluate(opp, _context(open_exposure=Decimal("200")), now=_now())

        assert res.approved is False
        assert any("EXCEEDS_MAX_TRADE_NOTIONAL" in r for r in res.rejection_reasons)
        assert any("EXCEEDS_MAX_OPEN_EXPOSURE" in r for r in res.rejection_reasons)


class TestRiskEngineRejections:
    def test_rejects_unprofitable_and_unverified_or_rejected_eligibility(self) -> None:
        engine = RiskEngine(_policy())
        ctx = _context()

        unprof = _triangular_opp(
            is_mathematically_profitable=False,
            is_profitable=False,
            execution_eligibility="rejected",
            net_profit=Decimal("-2"),
            net_return_percent=Decimal("-0.2"),
        )
        res_unprof = engine.evaluate(unprof, ctx, now=_now())
        assert res_unprof.approved is False
        assert any("NOT_MATHEMATICALLY_PROFITABLE" in r for r in res_unprof.rejection_reasons)
        assert any("EXECUTION_NOT_ELIGIBLE" in r for r in res_unprof.rejection_reasons)

        unverified = _cross_opp(
            execution_eligibility="unverified",
            capital_availability_status="unverified",
        )
        res_unver = engine.evaluate(unverified, ctx, now=_now())
        assert res_unver.approved is False
        assert any("EXECUTION_NOT_ELIGIBLE" in r for r in res_unver.rejection_reasons)
        assert any("CAPITAL_NOT_AVAILABLE" in r for r in res_unver.rejection_reasons)

    def test_rejects_missing_profit_return_and_notional_never_treating_as_zero(self) -> None:
        engine = RiskEngine(_policy(min_net_profit=Decimal("0"), min_net_return_percent=Decimal("0")))
        opp = _cross_opp(
            quote_amount_spent=None,
            net_profit=None,
            net_return_percent=None,
        )
        res = engine.evaluate(opp, _context(), now=_now())
        assert res.approved is False
        assert res.evaluated_notional is None
        assert res.evaluated_net_profit is None
        assert res.evaluated_net_return_percent is None
        assert any("MISSING_OR_INVALID_NOTIONAL" in r for r in res.rejection_reasons)
        assert any("MISSING_OR_INVALID_NET_PROFIT" in r for r in res.rejection_reasons)
        assert any("MISSING_OR_INVALID_NET_RETURN" in r for r in res.rejection_reasons)

    def test_collects_multiple_simultaneous_violations_and_currency_mismatch(self) -> None:
        engine = RiskEngine(_policy(currency="USDT"))
        ctx = _context(currency="INR", daily_pnl=Decimal("-100"), open_exposure=Decimal("1000"))
        opp = _triangular_opp(
            start_asset="INR",
            initial_investment=Decimal("1200"),
            residual_valuation_status="partial",
            net_profit=Decimal("1"),
            net_return_percent=Decimal("0.10"),
            is_mathematically_profitable=False,
            execution_eligibility="rejected",
        )
        res = engine.evaluate(opp, ctx, now=_now())
        assert res.approved is False
        joined = " ".join(res.rejection_reasons)
        for code in (
            "RESIDUAL_VALUATION_INCOMPLETE",
            "CURRENCY_MISMATCH",
            "NOT_MATHEMATICALLY_PROFITABLE",
            "EXECUTION_NOT_ELIGIBLE",
            "BELOW_MIN_NET_PROFIT",
            "BELOW_MIN_NET_RETURN_PERCENT",
            "EXCEEDS_MAX_TRADE_NOTIONAL",
            "EXCEEDS_MAX_OPEN_EXPOSURE",
            "DAILY_LOSS_LIMIT_REACHED",
        ):
            assert code in joined

    def test_rejects_unsupported_opportunity_type(self) -> None:
        engine = RiskEngine(_policy())
        with pytest.raises(TypeError, match="Unsupported opportunity type"):
            engine.evaluate("not-an-opportunity", _context(), now=_now())  # type: ignore[arg-type]


class TestIndependentExecutionStateAndTimestamps:
    @pytest.mark.parametrize("bad_constraints", ["failed", "unavailable"])
    def test_triangular_eligible_with_non_passed_constraints_rejected(
        self, bad_constraints: str
    ) -> None:
        engine = RiskEngine(_policy())
        opp = _triangular_opp(
            execution_eligibility="eligible",
            constraints_status=bad_constraints,
        )
        res = engine.evaluate(opp, _context(), now=_now())
        assert res.approved is False
        assert any("CONSTRAINTS_NOT_PASSED" in r for r in res.rejection_reasons)

    @pytest.mark.parametrize("bad_constraints", ["failed", "unavailable"])
    def test_cross_exchange_eligible_with_non_passed_constraints_rejected(
        self, bad_constraints: str
    ) -> None:
        engine = RiskEngine(_policy())
        opp = _cross_opp(
            execution_eligibility="eligible",
            constraints_status=bad_constraints,
        )
        res = engine.evaluate(opp, _context(), now=_now())
        assert res.approved is False
        assert any("CONSTRAINTS_NOT_PASSED" in r for r in res.rejection_reasons)

    @pytest.mark.parametrize("bad_freshness", ["stale", "future", "invalid", "skewed"])
    def test_cross_exchange_non_fresh_data_rejected(self, bad_freshness: str) -> None:
        engine = RiskEngine(_policy())
        opp = _cross_opp(
            execution_eligibility="eligible",
            data_freshness_status=bad_freshness,
        )
        res = engine.evaluate(opp, _context(), now=_now())
        assert res.approved is False
        assert any("MARKET_DATA_NOT_FRESH" in r for r in res.rejection_reasons)

    def test_rejects_naive_evaluation_timestamp(self) -> None:
        engine = RiskEngine(_policy())
        naive_now = datetime(2026, 12, 25, 12, 0, 0)
        with pytest.raises(ValueError, match="timezone-aware"):
            engine.evaluate(_triangular_opp(), _context(), now=naive_now)

    def test_normalizes_non_utc_aware_timestamp_to_utc(self) -> None:
        engine = RiskEngine(_policy())
        ist = timezone(timedelta(hours=5, minutes=30))
        ist_now = datetime(2026, 12, 25, 17, 30, 0, tzinfo=ist)
        res = engine.evaluate(_cross_opp(), _context(), now=ist_now)
        assert res.approved is True
        assert res.evaluation_timestamp.tzinfo == timezone.utc
        assert res.evaluation_timestamp == datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
