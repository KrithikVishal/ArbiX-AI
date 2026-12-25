"""Comprehensive offline unit tests for Milestone 4.0 cross-exchange arbitrage engine."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from app.data.collector import CollectionSnapshot
from app.data.models import OrderBookSnapshot
from app.data.storage import SnapshotStorage
from app.data.validator import MarketDataValidator
from app.risk.fees import FeeSchedule
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine
from app.strategies.opportunity import MarketConstraints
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


def _complete_constraints(
    *,
    amount_precision: int = 6,
    min_amount: str = "0.0001",
    min_cost: str = "5",
) -> MarketConstraints:
    return MarketConstraints(
        min_amount=Decimal(min_amount),
        min_cost=Decimal(min_cost),
        amount_precision=amount_precision,
        amount_precision_mode="decimal_places",
    )


class TestCrossExchangeExecutionAndFees:
    def test_profitable_opportunity_both_directions_and_independent_fees(self) -> None:
        t = _now()
        # Binance asks are cheap (90,000), Kraken bids are expensive (91,000).
        binance_book = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t)
        kraken_book = _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], t)

        fees = FeeSchedule(
            exchange_taker_fees={
                "binance": Decimal("0.001"),  # 0.10%
                "kraken": Decimal("0.002"),   # 0.20%
            }
        )
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=fees,
            validator=MarketDataValidator(max_age_seconds=15),
            min_profit_percent=Decimal("0.30"),
        )

        # Direction A: buy binance (ask 90000), sell kraken (bid 91000)
        opp_a = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=binance_book,
            sell_book=kraken_book,
            quote_amount=Decimal("9000"),
            now=t,
        )
        # Buy leg: 9000 / 90000 = 0.1 BTC gross; buy_fee = 0.0001 BTC; net_base = 0.0999 BTC
        assert opp_a.gross_base_quantity == Decimal("0.1")
        assert opp_a.buy_fee == Decimal("0.0001")
        assert opp_a.buy_fee_asset == "BTC"
        assert opp_a.net_base_quantity == Decimal("0.0999")
        assert opp_a.quote_amount_spent == Decimal("9000")
        # Sell leg: 0.0999 * 91000 = 9090.90 gross; sell_fee = 18.1818 USDT; net = 9072.7182 USDT
        assert opp_a.gross_quote_proceeds == Decimal("9090.9")
        assert opp_a.sell_fee == Decimal("18.1818")
        assert opp_a.sell_fee_asset == "USDT"
        assert opp_a.net_quote_proceeds == Decimal("9072.7182")
        assert opp_a.net_profit == Decimal("72.7182")
        assert opp_a.net_return_percent == (Decimal("72.7182") / Decimal("9000")) * Decimal("100")
        assert opp_a.buy_fee_rate == Decimal("0.001")
        assert opp_a.sell_fee_rate == Decimal("0.002")
        assert opp_a.gross_profit == Decimal("100")  # zero-fee: 0.1 * 91000 - 9000 = 100
        assert opp_a.buy_fee_quote_equivalent == Decimal("9.0000")
        assert opp_a.total_fees_quote == Decimal("27.1818")
        assert opp_a.gross_to_net_execution_delta_quote == Decimal("27.2818")
        assert opp_a.gross_profit - opp_a.gross_to_net_execution_delta_quote == opp_a.net_profit
        assert opp_a.is_mathematically_profitable is True
        # Missing constraints AND missing capital balances -> NOT eligible
        assert opp_a.constraints_status == "unavailable"
        assert opp_a.capital_availability_status == "unverified"
        assert opp_a.execution_eligibility == "unverified"

        # Direction B: buy kraken (ask 91100), sell binance (bid 89900) -> unprofitable
        opp_b = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="kraken",
            sell_exchange="binance",
            buy_book=kraken_book,
            sell_book=binance_book,
            quote_amount=Decimal("9000"),
            now=t,
        )
        assert opp_b.buy_fee_rate == Decimal("0.002")
        assert opp_b.sell_fee_rate == Decimal("0.001")
        assert opp_b.net_profit is not None and opp_b.net_profit < Decimal("0")
        assert opp_b.is_mathematically_profitable is False
        assert opp_b.execution_eligibility == "rejected"

        # Original snapshots untouched.
        assert binance_book.asks[0].quantity == Decimal("2")
        assert kraken_book.bids[0].quantity == Decimal("2")

    def test_unprofitable_after_fees_even_when_gross_spread_positive(self) -> None:
        t = _now()
        # Gross spread = +0.111% (90100 vs 90000), fees = 0.1% + 0.1% (~0.2%) -> net loss!
        buy_book = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t)
        sell_book = _book("kraken", "BTC/USDT", [["90100", "2"]], [["90200", "2"]], t)
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(
                exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.001")}
            ),
            min_profit_percent=Decimal("0"),
        )
        opp = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=buy_book,
            sell_book=sell_book,
            quote_amount=Decimal("9000"),
            now=t,
        )
        assert opp.gross_profit is not None and opp.gross_profit > Decimal("0")
        assert opp.net_profit is not None and opp.net_profit < Decimal("0")
        assert opp.is_mathematically_profitable is False
        assert opp.execution_eligibility == "rejected"

    def test_multi_level_ask_and_bid_consumption(self) -> None:
        t = _now()
        # Level 1 ask: 90000 * 0.05 = 4500 USDT
        # Level 2 ask: 90200 * 0.05 = 4510 USDT (total 9010 USDT for 0.1 BTC)
        buy_book = _book(
            "binance",
            "BTC/USDT",
            [["89900", "1"]],
            [["90000", "0.05"], ["90200", "0.05"]],
            t,
        )
        # Sell 0.1 BTC (zero fee) across two bid levels:
        # Level 1 bid: 0.04 * 91500 = 3660
        # Level 2 bid: 0.06 * 91000 = 5460 (total 9120 USDT)
        sell_book = _book(
            "kraken",
            "BTC/USDT",
            [["91500", "0.04"], ["91000", "0.06"]],
            [["92000", "1"]],
            t,
        )
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0")),
            min_profit_percent=Decimal("0"),
        )
        opp = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=buy_book,
            sell_book=sell_book,
            quote_amount=Decimal("9010"),
            now=t,
        )
        assert opp.buy_levels_consumed == 2
        assert opp.sell_levels_consumed == 2
        assert opp.buy_avg_price == Decimal("90100")
        assert opp.sell_avg_price == Decimal("91200")
        assert opp.net_profit == Decimal("110")

    def test_insufficient_buy_and_sell_depth_rejected(self) -> None:
        t = _now()
        thin_buy = _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "0.01"]], t)
        deep_sell = _book("kraken", "BTC/USDT", [["91000", "1"]], [["91100", "1"]], t)
        deep_buy = _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "1"]], t)
        thin_sell = _book("kraken", "BTC/USDT", [["91000", "0.01"]], [["91100", "1"]], t)
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0.001")),
        )

        opp_buy = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=thin_buy,
            sell_book=deep_sell,
            quote_amount=Decimal("9000"),
            now=t,
        )
        assert opp_buy.execution_eligibility == "rejected"
        assert any("INSUFFICIENT_LIQUIDITY" in r for r in opp_buy.rejection_reasons)

        opp_sell = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=deep_buy,
            sell_book=thin_sell,
            quote_amount=Decimal("9000"),
            now=t,
        )
        assert opp_sell.execution_eligibility == "rejected"
        assert any("INSUFFICIENT_LIQUIDITY" in r for r in opp_sell.rejection_reasons)


class TestEligibilityAndValidation:
    def test_execution_eligible_only_with_complete_constraints_and_capital(self) -> None:
        t = _now()
        buy_book = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t)
        sell_book = _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], t)
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(
                exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.001")}
            ),
            min_profit_percent=Decimal("0.30"),
        )
        c = _complete_constraints()

        # Complete constraints, NO balances -> unverified
        opp_no_cap = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=buy_book,
            sell_book=sell_book,
            quote_amount=Decimal("9000"),
            buy_constraints=c,
            sell_constraints=c,
            now=t,
        )
        assert opp_no_cap.is_mathematically_profitable is True
        assert opp_no_cap.constraints_status == "passed"
        assert opp_no_cap.capital_availability_status == "unverified"
        assert opp_no_cap.execution_eligibility == "unverified"

        # Complete constraints, INSUFFICIENT base balance on sell exchange -> rejected
        opp_low_cap = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=buy_book,
            sell_book=sell_book,
            quote_amount=Decimal("9000"),
            buy_constraints=c,
            sell_constraints=c,
            available_balances={
                "binance": {"USDT": Decimal("10000")},
                "kraken": {"BTC": Decimal("0.01")},
            },
            now=t,
        )
        assert opp_low_cap.capital_availability_status == "insufficient"
        assert opp_low_cap.execution_eligibility == "rejected"

        # Complete constraints AND sufficient pre-funded balances -> eligible
        opp_ok = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=buy_book,
            sell_book=sell_book,
            quote_amount=Decimal("9000"),
            buy_constraints=c,
            sell_constraints=c,
            available_balances={
                "binance": {"USDT": Decimal("10000")},
                "kraken": {"BTC": Decimal("0.5")},
            },
            now=t,
        )
        assert opp_ok.constraints_status == "passed"
        assert opp_ok.capital_availability_status == "available"
        assert opp_ok.execution_eligibility == "eligible"

    def test_rejects_stale_future_skewed_empty_wrong_exchange_symbol_and_derivative(self) -> None:
        t = _now()
        valid_b = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t)
        valid_k = _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], t)
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0.001")),
            validator=MarketDataValidator(max_age_seconds=15, max_future_skew_seconds=2),
            max_timestamp_skew_seconds=5.0,
        )

        # Stale
        stale = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t - timedelta(seconds=30))
        opp_stale = engine.evaluate_direction(
            symbol="BTC/USDT", buy_exchange="binance", sell_exchange="kraken", buy_book=stale, sell_book=valid_k, quote_amount=Decimal("1000"), now=t
        )
        assert opp_stale.data_freshness_status == "stale"
        assert opp_stale.execution_eligibility == "rejected"

        # Future
        future = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t + timedelta(seconds=10))
        opp_future = engine.evaluate_direction(
            symbol="BTC/USDT", buy_exchange="binance", sell_exchange="kraken", buy_book=future, sell_book=valid_k, quote_amount=Decimal("1000"), now=t
        )
        assert opp_future.data_freshness_status == "future"
        assert opp_future.execution_eligibility == "rejected"

        # Skewed
        skewed = _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], t - timedelta(seconds=8))
        opp_skew = engine.evaluate_direction(
            symbol="BTC/USDT", buy_exchange="binance", sell_exchange="kraken", buy_book=valid_b, sell_book=skewed, quote_amount=Decimal("1000"), now=t
        )
        assert opp_skew.data_freshness_status == "skewed"
        assert opp_skew.execution_eligibility == "rejected"

        # Empty book
        empty = _book("binance", "BTC/USDT", [], [], t)
        opp_empty = engine.evaluate_direction(
            symbol="BTC/USDT", buy_exchange="binance", sell_exchange="kraken", buy_book=empty, sell_book=valid_k, quote_amount=Decimal("1000"), now=t
        )
        assert opp_empty.data_freshness_status == "invalid"
        assert opp_empty.execution_eligibility == "rejected"

        # Wrong exchange identity
        wrong_ex = _book("coinbase", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t)
        opp_ex = engine.evaluate_direction(
            symbol="BTC/USDT", buy_exchange="binance", sell_exchange="kraken", buy_book=wrong_ex, sell_book=valid_k, quote_amount=Decimal("1000"), now=t
        )
        assert any("EXCHANGE_MISMATCH" in r for r in opp_ex.rejection_reasons)

        # Wrong internal symbol
        wrong_sym = _book("binance", "ETH/USDT", [["89900", "2"]], [["90000", "2"]], t)
        opp_sym = engine.evaluate_direction(
            symbol="BTC/USDT", buy_exchange="binance", sell_exchange="kraken", buy_book=wrong_sym, sell_book=valid_k, quote_amount=Decimal("1000"), now=t
        )
        assert any("SYMBOL_MISMATCH" in r for r in opp_sym.rejection_reasons)

        # Derivative colon symbol
        opp_deriv = engine.evaluate_direction(
            symbol="BTC/USDT:USDT", buy_exchange="binance", sell_exchange="kraken", buy_book=valid_b, sell_book=valid_k, quote_amount=Decimal("1000"), now=t
        )
        assert any("INVALID_OR_DERIVATIVE_SYMBOL" in r for r in opp_deriv.rejection_reasons)


class TestSnapshotDiscoveryRankingAndCLI:
    def test_no_common_symbol_and_mismatched_quote_currencies(self) -> None:
        t = _now()
        snapshot = CollectionSnapshot(
            collected_at=t,
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT", "BTC/USD"),
            order_books=(
                _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "1"]], t),
                _book("kraken", "BTC/USD", [["91000", "1"]], [["91100", "1"]], t),
                _book("binance", "BTC/USDT:USDT", [["89900", "1"]], [["90000", "1"]], t),
                _book("kraken", "BTC/USDT:USDT", [["91000", "1"]], [["91100", "1"]], t),
            ),
        )
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0.001")),
        )
        opps = engine.scan_snapshot(snapshot, quote_amount=Decimal("1000"), now=t)
        assert opps == []

    def test_independent_ledgers_and_net_return_ranking_and_cli_report(
        self, tmp_path: Path, capsys
    ) -> None:
        now = datetime.now(timezone.utc)
        snapshot = CollectionSnapshot(
            collected_at=now,
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT", "ETH/USDT"),
            order_books=(
                _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "1"]], now),
                _book("kraken", "BTC/USDT", [["91000", "1"]], [["91100", "1"]], now),
                _book("binance", "ETH/USDT", [["2990", "10"]], [["3000", "10"]], now),
                _book("kraken", "ETH/USDT", [["3100", "10"]], [["3110", "10"]], now),
            ),
            verified_spot_markets={
                "binance": ("BTC/USDT", "ETH/USDT"),
                "kraken": ("BTC/USDT", "ETH/USDT"),
            },
        )
        storage = SnapshotStorage(tmp_path / "snapshots")
        snap_path = storage.save_snapshot(snapshot)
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
        out = capsys.readouterr().out
        assert "Directions evaluated  : 4" in out
        assert "ETH/USDT" in out
        assert "BTC/USDT" in out

        # Verify report JSON was saved and ETH/USDT (~+3.12%) ranks above BTC/USDT (~+0.91%)
        reports = list(out_dir.glob("cross_exchange_*.json"))
        assert len(reports) == 1
        data = json.loads(reports[0].read_text(encoding="utf-8"))
        assert data["opportunities_evaluated"] == 4
        assert data["opportunities"][0]["symbol"] == "ETH/USDT"
        assert data["opportunities"][1]["symbol"] == "BTC/USDT"
