"""Deterministic offline unit tests for Milestone 5.2 portfolio-level risk screening."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.data.collector import CollectionSnapshot
from app.data.models import OrderBookSnapshot
from app.data.storage import SnapshotStorage
from app.risk.engine import RiskEngine
from app.risk.models import RiskContext
from app.risk.policy import RiskPolicy
from app.risk.portfolio import PortfolioRiskEngine
from app.risk.portfolio_models import PortfolioRiskState
from app.strategies.opportunity import CrossExchangeOpportunity, TriangularOpportunity
from run import main as cli_main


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


class TestPortfolioRiskStateValidation:
    @pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_non_finite_pnl(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            PortfolioRiskState(
                initial_daily_pnl=bad,  # type: ignore[arg-type]
                current_daily_pnl=Decimal("0"),
                projected_daily_pnl=Decimal("0"),
                initial_open_exposure=Decimal("0"),
                current_open_exposure=Decimal("0"),
                currency="USDT",
                approved_count=0,
                rejected_count=0,
            )

    @pytest.mark.parametrize("bad", [-1, "NaN", "Infinity", True, None])
    def test_rejects_negative_or_invalid_exposure(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            PortfolioRiskState(
                initial_daily_pnl=Decimal("0"),
                current_daily_pnl=Decimal("0"),
                projected_daily_pnl=Decimal("0"),
                initial_open_exposure=bad,  # type: ignore[arg-type]
                current_open_exposure=Decimal("0"),
                currency="USDT",
                approved_count=0,
                rejected_count=0,
            )

    def test_rejects_negative_and_bool_counts(self) -> None:
        with pytest.raises(ValidationError):
            PortfolioRiskState(
                initial_daily_pnl=Decimal("0"),
                current_daily_pnl=Decimal("0"),
                projected_daily_pnl=Decimal("0"),
                initial_open_exposure=Decimal("0"),
                current_open_exposure=Decimal("0"),
                currency="USDT",
                approved_count=-1,
                rejected_count=0,
            )
        with pytest.raises(ValidationError):
            PortfolioRiskState(
                initial_daily_pnl=Decimal("0"),
                current_daily_pnl=Decimal("0"),
                projected_daily_pnl=Decimal("0"),
                initial_open_exposure=Decimal("0"),
                current_open_exposure=Decimal("0"),
                currency="USDT",
                approved_count=True,  # type: ignore[arg-type]
                rejected_count=0,
            )


class TestPortfolioRiskBasicAndExposure:
    def test_empty_candidates(self) -> None:
        engine = PortfolioRiskEngine(RiskEngine(_policy()), _context(open_exposure=Decimal("100")))
        res = engine.evaluate_portfolio([], now=_now())
        assert res.total_candidates == 0
        assert res.approved_count == 0
        assert res.rejected_count == 0
        assert res.initial_state == res.final_state
        assert res.final_state.current_open_exposure == Decimal("100")

    def test_single_approved_and_single_individually_rejected(self) -> None:
        opp_ok = _tri()
        before = opp_ok.model_dump()
        opp_bad = _cross(execution_eligibility="unverified", capital_availability_status="unverified")
        engine = PortfolioRiskEngine(RiskEngine(_policy()), _context())

        res = engine.evaluate_portfolio([opp_ok, opp_bad], now=_now())
        assert res.total_candidates == 2
        assert res.approved_count == 1
        assert res.rejected_count == 1
        assert res.evaluated_opportunities[0].portfolio_approved is True
        assert res.evaluated_opportunities[0].risk_assessment.approved is True
        assert res.evaluated_opportunities[1].portfolio_approved is False
        assert res.evaluated_opportunities[1].risk_assessment.approved is False
        # Realized daily P&L unchanged; projected daily P&L updated hypothetically.
        assert res.final_state.current_daily_pnl == Decimal("0")
        assert res.final_state.projected_daily_pnl == Decimal("12")
        assert res.final_state.current_open_exposure == Decimal("600")
        # Original opportunity unchanged.
        assert opp_ok.model_dump() == before

    def test_aggregate_exposure_limit_and_separate_individual_approval(self) -> None:
        # Each candidate (600) is individually eligible against max_open_exposure=1500,
        # but together 600 + 600 + 600 = 1800 > 1500!
        # With initial exposure 300: 300 + 600 = 900 (OK), 900 + 600 = 1500 (exact boundary OK),
        # 1500 + 600 = 2100 (REJECTED at portfolio level, still individually approved!).
        opps = [_tri(initial_investment=Decimal("600")), _cross(quote_amount_spent=Decimal("600")), _tri(initial_investment=Decimal("600"))]
        engine = PortfolioRiskEngine(
            RiskEngine(_policy(max_open_exposure=Decimal("1500"))),
            _context(open_exposure=Decimal("300")),
        )
        res = engine.evaluate_portfolio(opps, now=_now())

        assert res.approved_count == 2
        assert res.rejected_count == 1
        c0, c1, c2 = res.evaluated_opportunities
        assert c0.portfolio_approved is True and c0.exposure_after_decision == Decimal("900")
        assert c1.portfolio_approved is True and c1.exposure_after_decision == Decimal("1500")
        assert c2.portfolio_approved is False
        # Individual assessment MUST remain approved!
        assert c2.risk_assessment.approved is True
        assert any("PORTFOLIO_EXPOSURE_LIMIT_EXCEEDED" in r for r in c2.portfolio_rejection_reasons)
        assert c2.exposure_after_decision == Decimal("1500")

    def test_individually_rejected_candidate_does_not_consume_exposure(self) -> None:
        bad = _tri(initial_investment=Decimal("800"), execution_eligibility="rejected")
        good = _cross(quote_amount_spent=Decimal("800"))
        engine = PortfolioRiskEngine(
            RiskEngine(_policy(max_open_exposure=Decimal("1000"))),
            _context(open_exposure=Decimal("0")),
        )
        res = engine.evaluate_portfolio([bad, good], now=_now())
        assert res.evaluated_opportunities[0].portfolio_approved is False
        assert res.evaluated_opportunities[0].exposure_after_decision == Decimal("0")
        assert res.evaluated_opportunities[1].portfolio_approved is True
        assert res.evaluated_opportunities[1].exposure_after_decision == Decimal("800")


class TestDailyPnLAndValidation:
    def test_daily_loss_limit_at_or_beyond_boundary_blocks_all(self) -> None:
        opp = _tri(net_profit=Decimal("100"), net_return_percent=Decimal("16.6"))
        for pnl in (Decimal("-50"), Decimal("-60")):
            engine = PortfolioRiskEngine(
                RiskEngine(_policy(max_daily_loss=Decimal("50"))),
                _context(daily_pnl=pnl),
            )
            res = engine.evaluate_portfolio([opp], now=_now())
            assert res.approved_count == 0
            assert res.rejected_count == 1
            assert res.final_state.current_daily_pnl == pnl
            assert res.final_state.projected_daily_pnl == pnl

    def test_currency_mismatch_in_constructor_and_candidate(self) -> None:
        with pytest.raises(ValueError, match="Currency mismatch"):
            PortfolioRiskEngine(RiskEngine(_policy(currency="USDT")), _context(currency="INR"))

        opp_inr = _tri(start_asset="INR")
        engine = PortfolioRiskEngine(RiskEngine(_policy(currency="USDT")), _context(currency="USDT"))
        res = engine.evaluate_portfolio([opp_inr], now=_now())
        assert res.approved_count == 0
        assert res.evaluated_opportunities[0].portfolio_approved is False
        assert any("CURRENCY_MISMATCH" in r for r in res.evaluated_opportunities[0].risk_assessment.rejection_reasons)

    def test_rejects_naive_timestamp_and_invalid_ordering(self) -> None:
        engine = PortfolioRiskEngine(RiskEngine(_policy()), _context())
        with pytest.raises(ValueError, match="timezone-aware"):
            engine.evaluate_portfolio([], now=datetime(2026, 12, 25, 12, 0, 0))
        with pytest.raises(ValueError, match="Unsupported candidate ordering"):
            engine.evaluate_portfolio([], ordering="random")  # type: ignore[arg-type]


class TestPolicyConsistency:
    def test_no_override_uses_underlying_risk_engine_policy(self) -> None:
        base_policy = _policy()
        risk_engine = RiskEngine(base_policy)
        portfolio_engine = PortfolioRiskEngine(risk_engine, _context())
        assert portfolio_engine.policy == base_policy
        res = portfolio_engine.evaluate_portfolio([_tri()], now=_now())
        assert res.screening_policy == risk_engine.policy

    def test_identical_policy_override_accepted(self) -> None:
        base_policy = _policy()
        identical_override = _policy()
        risk_engine = RiskEngine(base_policy)
        portfolio_engine = PortfolioRiskEngine(
            risk_engine, _context(), policy=identical_override
        )
        assert portfolio_engine.policy == risk_engine.policy
        res = portfolio_engine.evaluate_portfolio([_tri()], now=_now())
        assert res.screening_policy == risk_engine.policy

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("max_trade_notional", Decimal("2000")),
            ("max_daily_loss", Decimal("100")),
            ("max_open_exposure", Decimal("3000")),
            ("min_net_profit", Decimal("10")),
            ("min_net_return_percent", Decimal("1.00")),
            ("currency", "INR"),
        ],
    )
    def test_mismatched_policy_override_field_rejected(self, field: str, value: object) -> None:
        base_policy = _policy()
        override = _policy(**{field: value})
        with pytest.raises(ValueError, match=f"Policy mismatch.*{field}"):
            PortfolioRiskEngine(RiskEngine(base_policy), _context(), policy=override)


class TestDeterministicCandidateOrdering:
    def test_different_orderings_produce_deterministic_different_sets_and_preserve_indexes(self) -> None:
        # max_open_exposure = 1000
        # idx 0: notional 600, profit 10, return 1.6667%
        # idx 1: notional 600, profit 30, return 5.00%
        # idx 2: notional 400, profit 25, return 6.25%
        o0 = _tri(initial_investment=Decimal("600"), net_profit=Decimal("10"), net_return_percent=Decimal("1.6667"))
        o1 = _cross(quote_amount_spent=Decimal("600"), net_profit=Decimal("30"), net_return_percent=Decimal("5.00"))
        o2 = _tri(initial_investment=Decimal("400"), net_profit=Decimal("25"), net_return_percent=Decimal("6.25"))
        opps = [o0, o1, o2]

        engine = PortfolioRiskEngine(
            RiskEngine(_policy(max_open_exposure=Decimal("1000"))),
            _context(open_exposure=Decimal("0")),
        )

        # input order: picks o0 (600) + o2 (400) = 1000; rejects o1
        res_input = engine.evaluate_portfolio(opps, ordering="input", now=_now())
        assert [c.original_index for c in res_input.evaluated_opportunities] == [0, 1, 2]
        assert [c.portfolio_approved for c in res_input.evaluated_opportunities] == [True, False, True]
        assert res_input.final_state.projected_daily_pnl == Decimal("35")

        # net-profit-desc: order [o1 (30), o2 (25), o0 (10)] -> picks o1 (600) + o2 (400) = 1000; rejects o0
        res_profit = engine.evaluate_portfolio(opps, ordering="net-profit-desc", now=_now())
        assert [c.original_index for c in res_profit.evaluated_opportunities] == [1, 2, 0]
        assert [c.portfolio_approved for c in res_profit.evaluated_opportunities] == [True, True, False]
        assert res_profit.final_state.projected_daily_pnl == Decimal("55")

        # net-return-desc: order [o2 (6.25%), o1 (5.00%), o0 (1.6667%)] -> picks o2 (400) + o1 (600) = 1000; rejects o0
        res_return = engine.evaluate_portfolio(opps, ordering="net-return-desc", now=_now())
        assert [c.original_index for c in res_return.evaluated_opportunities] == [2, 1, 0]
        assert [c.portfolio_approved for c in res_return.evaluated_opportunities] == [True, True, False]
        assert res_return.final_state.projected_daily_pnl == Decimal("55")


class TestCLIPortfolioScreening:
    def test_cli_cross_exchange_portfolio_mode_writes_json_report(self, tmp_path: Path) -> None:
        now = datetime.now(timezone.utc)
        snapshot = CollectionSnapshot(
            collected_at=now,
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT",),
            order_books=(
                OrderBookSnapshot(
                    exchange="binance", symbol="BTC/USDT", bids=[["89900", "2"]], asks=[["90000", "2"]], timestamp=now
                ),
                OrderBookSnapshot(
                    exchange="kraken", symbol="BTC/USDT", bids=[["91000", "2"]], asks=[["91100", "2"]], timestamp=now
                ),
            ),
            verified_spot_markets={
                "binance": ("BTC/USDT",),
                "kraken": ("BTC/USDT",),
            },
        )
        snap_path = SnapshotStorage(tmp_path / "snapshots").save_snapshot(snapshot)
        out_dir = tmp_path / "scans"

        exit_code = cli_main(
            [
                "--scan-cross-exchange",
                "--snapshot",
                str(snap_path),
                "--output-dir",
                str(out_dir),
                "--log-file",
                str(tmp_path / "test.log"),
                "--investment",
                "9000",
                "--exchange-fee",
                "binance=0.001",
                "--exchange-fee",
                "kraken=0.002",
                "--enable-portfolio-risk",
                "--candidate-ordering",
                "net-profit-desc",
                "--risk-currency",
                "USDT",
                "--max-trade-notional",
                "10000",
                "--max-daily-loss",
                "100",
                "--max-open-exposure",
                "15000",
                "--risk-min-net-profit",
                "1",
                "--risk-min-net-return-percent",
                "0.30",
                "--daily-pnl",
                "0",
                "--open-exposure",
                "0",
            ]
        )
        assert exit_code == 0
        report = json.loads(
            next(out_dir.glob("cross_exchange_portfolio_*.json")).read_text(encoding="utf-8")
        )
        assert report["portfolio_risk_enabled"] is True
        assert report["candidate_ordering"] == "net-profit-desc"
        assert "initial_state" in report
        assert "final_state" in report
        assert report["total_candidates"] == 2
        assert len(report["evaluated_opportunities"]) == 2
        assert "risk_assessment" in report["evaluated_opportunities"][0]
        assert "portfolio_approved" in report["evaluated_opportunities"][0]
