"""Deterministic offline tests for Milestone 5.1 risk evaluation integration and CLI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.data.collector import CollectionSnapshot
from app.data.models import OrderBookSnapshot
from app.data.storage import SnapshotStorage
from app.risk.engine import RiskEngine
from app.risk.integration import (
    EvaluatedOpportunity,
    evaluate_opportunities,
    evaluate_opportunity,
)
from app.risk.models import RiskContext
from app.risk.policy import RiskPolicy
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
        "open_exposure": Decimal("100"),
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
        "final_balance": Decimal("1015"),
        "total_portfolio_value": Decimal("1015"),
        "residual_valuation_status": "complete",
        "net_profit": Decimal("15"),
        "net_return_percent": Decimal("1.50"),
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
        "net_profit": Decimal("12"),
        "net_return_percent": Decimal("1.20"),
        "data_freshness_status": "fresh",
        "constraints_status": "passed",
        "capital_availability_status": "available",
        "is_mathematically_profitable": True,
        "execution_eligibility": "eligible",
        "detection_timestamp": _now(),
    }
    data.update(overrides)
    return CrossExchangeOpportunity(**data)  # type: ignore[arg-type]


def _book(exchange: str, symbol: str, bid: str, ask: str, ts: datetime) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        exchange=exchange,
        symbol=symbol,
        bids=[[bid, "10"]],
        asks=[[ask, "10"]],
        timestamp=ts,
    )


class TestRiskIntegrationLayer:
    def test_triangular_approved_and_original_unchanged(self) -> None:
        opp = _triangular_opp()
        before = opp.model_dump()
        engine = RiskEngine(_policy())

        evaluated = evaluate_opportunity(opp, engine, _context(), now=_now())

        assert isinstance(evaluated, EvaluatedOpportunity)
        assert evaluated.risk_assessment.approved is True
        assert evaluated.risk_assessment.risk_status == "approved"
        assert evaluated.opportunity.model_dump() == before
        assert opp.model_dump() == before

    def test_cross_exchange_approved_and_rejected_retained(self) -> None:
        good = _cross_opp()
        bad = _cross_opp(quote_amount_spent=Decimal("2000"))  # exceeds max_trade_notional
        engine = RiskEngine(_policy())

        results = evaluate_opportunities([good, bad], engine, _context(), now=_now())

        assert len(results) == 2
        assert results[0].risk_assessment.approved is True
        assert results[1].risk_assessment.approved is False
        assert results[1].risk_assessment.risk_status == "rejected"
        assert any("EXCEEDS_MAX_TRADE_NOTIONAL" in r for r in results[1].risk_assessment.rejection_reasons)
        # Original execution_eligibility on opportunity must not be altered.
        assert results[1].opportunity.execution_eligibility == "eligible"

    def test_risk_evaluation_failure_fails_closed(self) -> None:
        opp = _cross_opp()
        broken_engine = MagicMock(spec=RiskEngine)
        broken_engine.policy = _policy()
        broken_engine.evaluate.side_effect = RuntimeError("Unexpected evaluator crash")

        evaluated = evaluate_opportunity(opp, broken_engine, _context(), now=_now())

        assert evaluated.risk_assessment.approved is False
        assert evaluated.risk_assessment.risk_status == "rejected"
        assert any("RISK_EVALUATION_ERROR" in r for r in evaluated.risk_assessment.rejection_reasons)

    def test_naive_timestamp_fails_closed_via_integration_layer(self) -> None:
        opp = _triangular_opp()
        engine = RiskEngine(_policy())
        naive_now = datetime(2026, 12, 25, 12, 0, 0)

        evaluated = evaluate_opportunity(opp, engine, _context(), now=naive_now)

        assert evaluated.risk_assessment.approved is False
        assert any("RISK_EVALUATION_ERROR" in r for r in evaluated.risk_assessment.rejection_reasons)


class TestCLIRiskIntegration:
    def _save_cross_snapshot(self, tmp_path: Path) -> Path:
        now = datetime.now(timezone.utc)
        snapshot = CollectionSnapshot(
            collected_at=now,
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT",),
            order_books=(
                _book("binance", "BTC/USDT", "89900", "90000", now),
                _book("kraken", "BTC/USDT", "91000", "91100", now),
            ),
            verified_spot_markets={
                "binance": ("BTC/USDT",),
                "kraken": ("BTC/USDT",),
            },
        )
        return SnapshotStorage(tmp_path / "snapshots").save_snapshot(snapshot)

    def _save_tri_snapshot(self, tmp_path: Path) -> Path:
        now = datetime.now(timezone.utc)
        snapshot = CollectionSnapshot(
            collected_at=now,
            exchanges=("binance",),
            symbols=("BTC/USDT", "ETH/BTC", "ETH/USDT"),
            order_books=(
                _book("binance", "BTC/USDT", "89900", "90000", now),
                _book("binance", "ETH/BTC", "0.0399", "0.0400", now),
                _book("binance", "ETH/USDT", "3672", "3680", now),
            ),
        )
        return SnapshotStorage(tmp_path / "snapshots").save_snapshot(snapshot)

    def _risk_args(self, **overrides: str) -> list[str]:
        base = {
            "--risk-currency": "USDT",
            "--max-trade-notional": "10000",
            "--max-daily-loss": "100",
            "--max-open-exposure": "15000",
            "--risk-min-net-profit": "1",
            "--risk-min-net-return-percent": "0.30",
            "--daily-pnl": "0",
            "--open-exposure": "0",
        }
        base.update(overrides)
        args = ["--enable-risk-check"]
        for k, v in base.items():
            args.extend([k, v])
        return args

    def test_cross_exchange_cli_with_risk_writes_separate_risk_assessment_json(
        self, tmp_path: Path
    ) -> None:
        snap_path = self._save_cross_snapshot(tmp_path)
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
                *self._risk_args(),
            ]
        )
        assert exit_code == 0
        report = json.loads(next(out_dir.glob("cross_exchange_*.json")).read_text(encoding="utf-8"))
        assert report["risk_evaluation_enabled"] is True
        assert report["opportunities_evaluated"] == 2
        assert report["risk_rejected"] == 2
        first = report["opportunities"][0]
        assert "opportunity" in first
        assert "risk_assessment" in first
        assert first["risk_assessment"]["approved"] is False
        assert first["risk_assessment"]["risk_status"] == "rejected"
        assert isinstance(first["risk_assessment"]["evaluation_timestamp"], str)
        assert first["opportunity"]["buy_fee_rate"] == "0.001"
        assert first["opportunity"]["sell_fee_rate"] == "0.002"

    def test_triangular_cli_with_risk_writes_json_report_keeping_rejected(
        self, tmp_path: Path
    ) -> None:
        snap_path = self._save_tri_snapshot(tmp_path)
        out_dir = tmp_path / "scans"

        exit_code = cli_main(
            [
                "--scan-triangular",
                "--snapshot",
                str(snap_path),
                "--output-dir",
                str(out_dir),
                "--log-file",
                str(tmp_path / "test.log"),
                "--start-asset",
                "USDT",
                "--investment",
                "1000",
                "--exchange-fee",
                "binance=0.001",
                *self._risk_args(**{"--max-trade-notional": "500"}),
            ]
        )
        assert exit_code == 0
        report = json.loads(next(out_dir.glob("triangular_*.json")).read_text(encoding="utf-8"))
        assert report["risk_evaluation_enabled"] is True
        assert report["opportunities_evaluated"] >= 1
        assert report["risk_rejected"] == report["opportunities_evaluated"]
        item = report["opportunities"][0]
        assert "opportunity" in item
        assert "risk_assessment" in item
        assert any(
            "EXCEEDS_MAX_TRADE_NOTIONAL" in r for r in item["risk_assessment"]["rejection_reasons"]
        )

    def test_cli_without_risk_flags_preserves_original_format(self, tmp_path: Path) -> None:
        snap_path = self._save_cross_snapshot(tmp_path)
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
                "--fee-rate",
                "0.001",
            ]
        )
        assert exit_code == 0
        report = json.loads(next(out_dir.glob("cross_exchange_*.json")).read_text(encoding="utf-8"))
        assert "risk_evaluation_enabled" not in report
        assert "symbol" in report["opportunities"][0]

    def test_cli_missing_risk_policy_or_context_fails_clearly(self, tmp_path: Path, capsys) -> None:
        snap_path = self._save_cross_snapshot(tmp_path)

        # Enabled without any policy/context flags
        code1 = cli_main(
            [
                "--scan-cross-exchange",
                "--snapshot",
                str(snap_path),
                "--fee-rate",
                "0.001",
                "--enable-risk-check",
            ]
        )
        assert code1 == 2
        err1 = capsys.readouterr().err
        assert "--daily-pnl" in err1
        assert "--open-exposure" in err1
        assert "--max-trade-notional" in err1

        # Policy supplied, but daily_pnl and open_exposure omitted (must NOT assume zero)
        code2 = cli_main(
            [
                "--scan-cross-exchange",
                "--snapshot",
                str(snap_path),
                "--fee-rate",
                "0.001",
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
            ]
        )
        assert code2 == 2
        err2 = capsys.readouterr().err
        assert "--daily-pnl" in err2
        assert "--open-exposure" in err2

    @pytest.mark.parametrize(
        "override",
        [
            {"--max-trade-notional": "abc"},
            {"--max-trade-notional": "NaN"},
            {"--max-daily-loss": "Infinity"},
            {"--open-exposure": "-10"},
            {"--risk-min-net-return-percent": "101"},
        ],
    )
    def test_cli_rejects_invalid_decimal_risk_values(
        self, tmp_path: Path, override: dict[str, str]
    ) -> None:
        exit_code = cli_main(
            [
                "--scan-cross-exchange",
                "--snapshot",
                str(tmp_path / "unused.json"),
                "--fee-rate",
                "0.001",
                *self._risk_args(**override),
            ]
        )
        assert exit_code == 2
