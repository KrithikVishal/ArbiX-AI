"""Comprehensive offline unit tests for TriangularArbitrageEngine."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.data.collector import CollectionSnapshot
from app.data.models import OrderBookSnapshot
from app.data.storage import SnapshotStorage
from app.data.validator import MarketDataValidator
from app.risk.fees import FeeSchedule
from app.strategies.cycle_finder import find_triangular_cycles
from app.strategies.opportunity import MarketConstraints
from app.strategies.triangular import (
    ConversionError,
    TriangularArbitrageEngine,
    convert_using_order_book,
)
from run import main as cli_main


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _book(
    exchange: str,
    symbol: str,
    bids: list[list[str]],
    asks: list[list[str]],
    ts: datetime | None = None,
) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        exchange=exchange,
        symbol=symbol,
        bids=bids,
        asks=asks,
        timestamp=ts or _now(),
    )


def _profitable_books(ts: datetime | None = None) -> dict[str, OrderBookSnapshot]:
    """Synthetic books where USDT -> BTC -> ETH -> USDT yields ~+1.69% after 0.1% fee/leg."""
    t = ts or _now()
    return {
        "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t),
        "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "50"]], [["0.0400", "50"]], t),
        "ETH/USDT": _book("binance", "ETH/USDT", [["3672", "50"]], [["3680", "50"]], t),
    }


def _cycle(exchange: str = "binance", path: str = "USDT -> BTC -> ETH -> USDT"):
    cycles = find_triangular_cycles(exchange, ["BTC/USDT", "ETH/BTC", "ETH/USDT"], start_asset="USDT")
    return next(c for c in cycles if c.path == path)


class TestOrderBookConversions:
    def test_bid_side_direct_conversion_sell_base(self) -> None:
        book = _book("binance", "BTC/USDT", [["90000", "1"], ["89900", "2"]], [["90100", "1"]])
        res = convert_using_order_book(
            book,
            input_asset="BTC",
            input_amount=Decimal("0.5"),
            fee_rate=Decimal("0.001"),
        )
        assert res.direction == "sell_base"
        assert res.input_asset == "BTC"
        assert res.output_asset == "USDT"
        assert res.gross_output_amount == Decimal("45000")
        assert res.fee_amount == Decimal("45.000")
        assert res.net_output_amount == Decimal("44955.000")
        assert res.effective_price == Decimal("90000")
        assert res.levels_consumed == 1
        assert res.constraints_status == "unavailable"

    def test_ask_side_inverse_conversion_buy_base(self) -> None:
        book = _book("binance", "BTC/USDT", [["90000", "1"]], [["90100", "1"], ["90200", "2"]])
        res = convert_using_order_book(
            book,
            input_asset="USDT",
            input_amount=Decimal("9010"),
            fee_rate=Decimal("0.001"),
        )
        assert res.direction == "buy_base"
        assert res.input_asset == "USDT"
        assert res.output_asset == "BTC"
        assert res.gross_output_amount == Decimal("0.1")
        assert res.fee_amount == Decimal("0.0001")
        assert res.net_output_amount == Decimal("0.0999")
        assert res.effective_price == Decimal("90100")
        assert res.levels_consumed == 1

    def test_multi_level_order_book_consumption(self) -> None:
        book = _book(
            "binance",
            "BTC/USDT",
            [["89900", "1"]],
            [["90000", "0.001"], ["90100", "0.002"], ["90300", "0.005"]],
        )
        # Level 1 cost = 90.00, Level 2 cost = 180.20, remaining 180.60 from Level 3 = 0.002 BTC
        spend = Decimal("450.80")
        res = convert_using_order_book(
            book,
            input_asset="USDT",
            input_amount=spend,
            fee_rate=Decimal("0"),
        )
        assert res.levels_consumed == 3
        assert res.gross_output_amount == Decimal("0.005")
        expected_vwap = spend / Decimal("0.005")
        assert res.effective_price == expected_vwap

    def test_insufficient_order_book_liquidity_rejected(self) -> None:
        book = _book("binance", "BTC/USDT", [["89900", "0.001"]], [["90000", "0.001"]])
        with pytest.raises(ConversionError) as exc_info:
            convert_using_order_book(
                book,
                input_asset="USDT",
                input_amount=Decimal("500"),
                fee_rate=Decimal("0.001"),
            )
        assert exc_info.value.code == "INSUFFICIENT_LIQUIDITY"

    def test_min_amount_constraint_violation(self) -> None:
        book = _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "1"]])
        constraints = MarketConstraints(min_amount=Decimal("0.01"))
        with pytest.raises(ConversionError) as exc_info:
            convert_using_order_book(
                book,
                input_asset="USDT",
                input_amount=Decimal("90"),  # buys 0.001 BTC < 0.01 min_amount
                fee_rate=Decimal("0.001"),
                constraints=constraints,
            )
        assert exc_info.value.code == "MIN_AMOUNT_VIOLATION"

    def test_min_cost_constraint_violation(self) -> None:
        book = _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "1"]])
        constraints = MarketConstraints(min_cost=Decimal("100"))
        with pytest.raises(ConversionError) as exc_info:
            convert_using_order_book(
                book,
                input_asset="BTC",
                input_amount=Decimal("0.0005"),  # notional 44.95 USDT < 100
                fee_rate=Decimal("0.001"),
                constraints=constraints,
            )
        assert exc_info.value.code == "MIN_COST_VIOLATION"

    def test_invalid_price_and_quantity_rejected_by_model(self) -> None:
        with pytest.raises(ValidationError):
            OrderBookSnapshot(
                exchange="binance",
                symbol="BTC/USDT",
                bids=[["-100", "1"]],
                asks=[["90000", "1"]],
                timestamp=_now(),
            )
        with pytest.raises(ValidationError):
            OrderBookSnapshot(
                exchange="binance",
                symbol="BTC/USDT",
                bids=[["89900", "-1"]],
                asks=[["90000", "1"]],
                timestamp=_now(),
            )


class TestTriangularOpportunityEvaluation:
    def test_profitable_triangular_arbitrage_and_fee_application(self) -> None:
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
            validator=MarketDataValidator(max_age_seconds=15),
            min_profit_percent=Decimal("0.30"),
        )
        opp = engine.evaluate_cycle(
            _cycle(),
            _profitable_books(),
            Decimal("1000"),
            now=_now(),
        )
        assert opp.is_profitable is True
        assert len(opp.legs) == 3
        assert all(leg.fee_rate == Decimal("0.001") for leg in opp.legs)
        assert all(leg.fee_amount > Decimal("0") for leg in opp.legs)
        assert opp.gross_profit is not None and opp.gross_profit > Decimal("0")
        assert opp.total_fees is not None and opp.total_fees > Decimal("0")
        assert opp.net_profit is not None and opp.net_profit > Decimal("0")
        assert opp.net_profit == opp.final_balance - opp.initial_investment
        assert opp.net_profit == opp.gross_profit - opp.total_fees
        assert opp.is_mathematically_profitable is True
        assert opp.is_profitable is True
        assert opp.constraints_status == "unavailable"
        assert opp.execution_eligibility == "unverified"
        assert any("CONSTRAINTS_UNAVAILABLE" in r for r in opp.rejection_reasons)

        # Verify JSON serialization preserves Decimal values cleanly as strings.
        payload = json.loads(opp.model_dump_json())
        assert payload["initial_investment"] == "1000"
        assert isinstance(payload["net_profit"], str)

    def test_unprofitable_triangular_arbitrage(self) -> None:
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]]),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "50"]], [["0.0400", "50"]]),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3500", "50"]], [["3510", "50"]]),
        }
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
            validator=MarketDataValidator(max_age_seconds=15),
            min_profit_percent=Decimal("0.30"),
        )
        opp = engine.evaluate_cycle(_cycle(), books, Decimal("1000"), now=_now())
        assert opp.is_profitable is False
        assert opp.net_profit is not None and opp.net_profit < Decimal("0")
        assert any("BELOW_MIN_PROFIT" in r for r in opp.rejection_reasons)

    def test_profitable_before_fees_unprofitable_after_fees(self) -> None:
        # Gross return: (3607 / (90000 * 0.04)) - 1 = +0.1944% (profitable before fees)
        # After 0.10% fee on 3 legs (~0.30% drag): net return ~ -0.106% (unprofitable after fees)
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]]),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "50"]], [["0.0400", "50"]]),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3607", "50"]], [["3610", "50"]]),
        }
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
            validator=MarketDataValidator(max_age_seconds=15),
            min_profit_percent=Decimal("0.10"),
        )
        opp = engine.evaluate_cycle(_cycle(), books, Decimal("1000"), now=_now())
        assert opp.gross_profit is not None and opp.gross_profit > Decimal("0")
        assert opp.net_profit is not None and opp.net_profit < Decimal("0")
        assert opp.is_profitable is False

    def test_different_exchange_fees_change_profitability(self) -> None:
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]]),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "50"]], [["0.0400", "50"]]),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3618", "50"]], [["3620", "50"]]),
        }
        low_fee_engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.0005")}),
            min_profit_percent=Decimal("0.10"),
        )
        high_fee_engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.0030")}),
            min_profit_percent=Decimal("0.10"),
        )
        opp_low = low_fee_engine.evaluate_cycle(_cycle(), books, Decimal("1000"), now=_now())
        opp_high = high_fee_engine.evaluate_cycle(_cycle(), books, Decimal("1000"), now=_now())
        assert opp_low.is_profitable is True
        assert opp_high.is_profitable is False

    def test_rejects_missing_order_book_stale_data_and_empty_book(self) -> None:
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
            validator=MarketDataValidator(max_age_seconds=15),
        )
        # Missing book
        missing = _profitable_books()
        del missing["ETH/BTC"]
        opp_missing = engine.evaluate_cycle(_cycle(), missing, Decimal("1000"), now=_now())
        assert opp_missing.is_profitable is False
        assert any("MISSING_ORDER_BOOK" in r for r in opp_missing.rejection_reasons)

        # Stale book
        stale = _profitable_books()
        stale["BTC/USDT"] = _book(
            "binance",
            "BTC/USDT",
            [["89900", "2"]],
            [["90000", "2"]],
            ts=_now() - timedelta(seconds=30),
        )
        opp_stale = engine.evaluate_cycle(_cycle(), stale, Decimal("1000"), now=_now())
        assert opp_stale.is_profitable is False
        assert any("STALE_DATA" in r for r in opp_stale.rejection_reasons)

        # Empty book
        empty = _profitable_books()
        empty["ETH/USDT"] = _book("binance", "ETH/USDT", [], [])
        opp_empty = engine.evaluate_cycle(_cycle(), empty, Decimal("1000"), now=_now())
        assert opp_empty.is_profitable is False
        assert any("EMPTY_ORDER_BOOK" in r for r in opp_empty.rejection_reasons)

    def test_rejects_zero_and_negative_investment(self) -> None:
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
        )
        for bad in (Decimal("0"), Decimal("-500")):
            opp = engine.evaluate_cycle(_cycle(), _profitable_books(), bad, now=_now())
            assert opp.is_profitable is False
            assert any("INVALID_INVESTMENT" in r for r in opp.rejection_reasons)

    def test_rejects_timestamp_inconsistency_across_cycle(self) -> None:
        t0 = _now()
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t0),
            "ETH/BTC": _book(
                "binance", "ETH/BTC", [["0.0399", "50"]], [["0.0400", "50"]], t0 - timedelta(seconds=8)
            ),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3672", "50"]], [["3680", "50"]], t0),
        }
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
            validator=MarketDataValidator(max_age_seconds=15),
            max_timestamp_skew_seconds=5.0,
        )
        opp = engine.evaluate_cycle(_cycle(), books, Decimal("1000"), now=t0)
        assert opp.is_profitable is False
        assert any("TIMESTAMP_INCONSISTENCY" in r for r in opp.rejection_reasons)

    def test_rejects_depth_exhaustion_during_cycle_evaluation(self) -> None:
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "0.005"]], [["90000", "0.005"]]),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "50"]], [["0.0400", "50"]]),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3672", "50"]], [["3680", "50"]]),
        }
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
        )
        opp = engine.evaluate_cycle(_cycle(), books, Decimal("1000"), now=_now())
        assert opp.is_profitable is False
        assert any("INSUFFICIENT_LIQUIDITY" in r for r in opp.rejection_reasons)

    def test_scan_snapshot_and_cli_integration(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Use current UTC time so CLI validator sees fresh data
        now = datetime.now(timezone.utc)
        books = tuple(_profitable_books(ts=now).values())
        snapshot = CollectionSnapshot(
            collected_at=now,
            exchanges=("binance",),
            symbols=("BTC/USDT", "ETH/BTC", "ETH/USDT"),
            order_books=books,
        )
        storage = SnapshotStorage(tmp_path / "snapshots")
        saved_path = storage.save_snapshot(snapshot)

        exit_code = cli_main(
            [
                "--scan-triangular",
                "--snapshot",
                str(saved_path),
                "--log-file",
                str(tmp_path / "test.log"),
                "--start-asset",
                "USDT",
                "--investment",
                "1000",
                "--fee-rate",
                "0.001",
            ]
        )
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "MATH_PROFIT" in out
        assert "UNVERIFIED" in out
        assert "USDT -> BTC -> ETH -> USDT" in out
