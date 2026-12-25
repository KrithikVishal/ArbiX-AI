"""Offline unit tests for Milestone 4.1 cross-exchange data integrity and fee accounting."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.data.collector import CollectionSnapshot, MarketDataCollector
from app.data.models import OrderBookSnapshot
from app.data.storage import SnapshotStorage
from app.data.validator import MarketDataValidator
from app.exchanges.factory import create_exchange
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


def _complete_constraints() -> MarketConstraints:
    return MarketConstraints(
        min_amount=Decimal("0.0001"),
        min_cost=Decimal("5"),
        amount_precision=6,
        amount_precision_mode="decimal_places",
    )


class TestPositiveSpotVerification:
    def test_verified_spot_markets_stored_and_accepted(self) -> None:
        now = _now()
        now_ms = int(now.timestamp() * 1000)

        def _client(markets: dict[str, object]) -> MagicMock:
            c = MagicMock()
            c.enableRateLimit = True
            c.fetch_time.return_value = now_ms
            c.markets = markets
            c.fetch_ticker.side_effect = lambda sym: {
                "symbol": sym,
                "bid": 90000.0,
                "ask": 90100.0,
                "last": 90050.0,
                "baseVolume": 5.0,
                "timestamp": now_ms,
            }
            c.fetch_order_book.side_effect = lambda sym, limit=20: {
                "bids": [[90000.0, 2.0]],
                "asks": [[90100.0, 2.0]],
                "timestamp": now_ms,
            }
            return c

        binance = create_exchange(
            "binance",
            client=_client(
                {
                    "BTC/USDT": {"active": True, "spot": True, "type": "spot"},
                    "BTC/USDT:USDT": {"active": True, "swap": True, "type": "swap"},
                }
            ),
        )
        kraken = create_exchange(
            "kraken",
            client=_client(
                {
                    "BTC/USDT": {"active": True, "spot": True, "type": "spot"},
                }
            ),
        )
        collector = MarketDataCollector(
            [binance, kraken],
            validator=MarketDataValidator(max_age_seconds=15),
            symbols=("BTC/USDT", "BTC/USDT:USDT"),
            require_spot_verification=True,
        )
        snapshot = collector.collect_once(now=now)
        assert snapshot.verified_spot_markets == {
            "binance": ("BTC/USDT",),
            "kraken": ("BTC/USDT",),
        }
        assert {b.symbol for b in snapshot.order_books} == {"BTC/USDT"}

        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0.001")),
            validator=MarketDataValidator(max_age_seconds=15),
        )
        opps = engine.scan_snapshot(snapshot, quote_amount=Decimal("1000"), now=now)
        assert len(opps) == 2
        assert all(o.data_freshness_status == "fresh" for o in opps)

    def test_collector_skips_exchange_when_spot_verification_unavailable(self) -> None:
        now = _now()
        now_ms = int(now.timestamp() * 1000)
        client = MagicMock()
        client.enableRateLimit = True
        client.fetch_time.return_value = now_ms
        client.markets = {}
        client.load_markets.return_value = {}

        adapter = create_exchange("binance", client=client)
        collector = MarketDataCollector(
            [adapter],
            symbols=("BTC/USDT",),
            require_spot_verification=True,
        )
        snapshot = collector.collect_once(now=now)
        assert snapshot.order_books == ()
        assert snapshot.verified_spot_markets is None
        assert len(snapshot.errors) == 1
        assert "verified" in snapshot.errors[0].message.lower()

    def test_old_snapshot_without_spot_verification_metadata_rejected(self) -> None:
        t = _now()
        snapshot = CollectionSnapshot(
            collected_at=t,
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT",),
            order_books=(
                _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t),
                _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], t),
            ),
            # verified_spot_markets intentionally omitted (None)
        )
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0.001")),
            min_profit_percent=Decimal("0"),
        )
        opps = engine.scan_snapshot(snapshot, quote_amount=Decimal("1000"), now=t)
        assert len(opps) == 2
        assert all(o.is_mathematically_profitable is False for o in opps)
        assert all(o.execution_eligibility == "rejected" for o in opps)
        assert all(
            any("SPOT_VERIFICATION_MISSING" in r for r in o.rejection_reasons) for o in opps
        )

    def test_unverified_market_on_one_exchange_rejected(self) -> None:
        t = _now()
        snapshot = CollectionSnapshot(
            collected_at=t,
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT",),
            order_books=(
                _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t),
                _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], t),
            ),
            verified_spot_markets={
                "binance": ("BTC/USDT",),
                "kraken": (),  # missing BTC/USDT
            },
        )
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0.001")),
        )
        opps = engine.scan_snapshot(snapshot, quote_amount=Decimal("1000"), now=t)
        assert len(opps) == 2
        assert all(
            any("SPOT_MARKET_UNVERIFIED" in r for r in o.rejection_reasons) for o in opps
        )


class TestCLIFeeConfiguration:
    def _write_live_snapshot(self, tmp_path: Path) -> Path:
        now = datetime.now(timezone.utc)
        snapshot = CollectionSnapshot(
            collected_at=now,
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT",),
            order_books=(
                _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], now),
                _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], now),
            ),
            verified_spot_markets={
                "binance": ("BTC/USDT",),
                "kraken": ("BTC/USDT",),
            },
        )
        return SnapshotStorage(tmp_path / "snapshots").save_snapshot(snapshot)

    def test_cli_per_exchange_fees_override_fallback(self, tmp_path: Path) -> None:
        snap_path = self._write_live_snapshot(tmp_path)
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
                "Binance=0.001",
                "--exchange-fee",
                "KRAKEN=0.003",
                "--fee-rate",
                "0.005",  # fallback must NOT override explicit exchange fees
            ]
        )
        assert exit_code == 0
        report = json.loads(next(out_dir.glob("cross_exchange_*.json")).read_text(encoding="utf-8"))
        opp_b_to_k = next(
            o for o in report["opportunities"] if o["buy_exchange"] == "binance"
        )
        assert opp_b_to_k["buy_fee_rate"] == "0.001"
        assert opp_b_to_k["sell_fee_rate"] == "0.003"

    def test_cli_missing_fee_config_rejected_without_silent_default(
        self, tmp_path: Path
    ) -> None:
        snap_path = self._write_live_snapshot(tmp_path)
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
                # Only binance specified, NO --fee-rate fallback for kraken!
                "--exchange-fee",
                "binance=0.001",
            ]
        )
        assert exit_code == 0
        report = json.loads(next(out_dir.glob("cross_exchange_*.json")).read_text(encoding="utf-8"))
        assert all(o["execution_eligibility"] == "rejected" for o in report["opportunities"])
        assert all(
            any("MISSING_FEE_CONFIG" in r for r in o["rejection_reasons"])
            for o in report["opportunities"]
        )

    @pytest.mark.parametrize(
        "bad_args",
        [
            ["--exchange-fee", "binance0.001"],
            ["--exchange-fee", "=0.001"],
            ["--exchange-fee", "binance=-0.001"],
            ["--exchange-fee", "binance=1.0"],
            ["--exchange-fee", "binance=NaN"],
            ["--exchange-fee", "binance=Infinity"],
            ["--exchange-fee", "binance=0.001", "--exchange-fee", "BINANCE=0.002"],
        ],
    )
    def test_cli_rejects_invalid_exchange_fee_arguments(
        self, tmp_path: Path, bad_args: list[str]
    ) -> None:
        exit_code = cli_main(
            [
                "--scan-cross-exchange",
                "--snapshot",
                str(tmp_path / "unused.json"),
                *bad_args,
            ]
        )
        assert exit_code == 2


class TestActualFeesVsExecutionDelta:
    def test_different_depth_levels_between_gross_and_fee_inclusive_simulations(self) -> None:
        t = _now()
        # Buy 0.1 BTC @ 90000 on binance (buy_fee 0.01 = 1% -> gross 0.1 BTC, net 0.099 BTC)
        buy_book = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t)
        # Sell side has two bid levels:
        #   Level 1: 91000 for 0.099 BTC
        #   Level 2: 90500 for 0.05  BTC
        # Fee-inclusive simulation sells 0.099 BTC -> consumes ONLY 1 level!
        # Zero-fee simulation sells 0.100 BTC -> consumes 2 levels!
        sell_book = _book(
            "kraken",
            "BTC/USDT",
            [["91000", "0.099"], ["90500", "0.05"]],
            [["92000", "2"]],
            t,
        )
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(
                exchange_taker_fees={"binance": Decimal("0.01"), "kraken": Decimal("0.002")}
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
        assert opp.sell_levels_consumed == 1
        assert opp.buy_fee == Decimal("0.001")
        assert opp.buy_fee_quote_equivalent == Decimal("90.000")
        # sell gross = 0.099 * 91000 = 9009, sell fee = 9009 * 0.002 = 18.018
        assert opp.sell_fee == Decimal("18.018")
        assert opp.total_fees_quote == Decimal("108.018")
        # zero-fee gross proceeds = 0.099 * 91000 + 0.001 * 90500 = 9099.5 -> gross_profit = 99.5
        assert opp.gross_profit == Decimal("99.5")
        assert opp.net_profit == Decimal("9009") - Decimal("18.018") - Decimal("9000")
        # Execution delta includes depth/quantity effect, so it differs from actual total_fees_quote!
        assert opp.gross_to_net_execution_delta_quote == opp.gross_profit - opp.net_profit
        assert opp.gross_to_net_execution_delta_quote != opp.total_fees_quote


class TestDuplicateOrderBooks:
    def test_rejects_duplicate_books_with_different_prices_timestamps_and_casing(self) -> None:
        t = _now()
        snapshot = CollectionSnapshot(
            collected_at=t,
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT", "ETH/USDT"),
            order_books=(
                # Duplicate BTC/USDT on binance with casing collision & different prices
                _book("Binance", "btc/usdt", [["89900", "2"]], [["90000", "2"]], t),
                _book("binance", "BTC/USDT", [["89800", "2"]], [["89950", "2"]], t),
                _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], t),
                # Duplicate ETH/USDT on kraken with different timestamps & quantities
                _book("binance", "ETH/USDT", [["2990", "5"]], [["3000", "5"]], t),
                _book("kraken", "ETH/USDT", [["3100", "5"]], [["3110", "5"]], t),
                _book("kraken", "ETH/USDT", [["3100", "9"]], [["3110", "9"]], t - timedelta(seconds=1)),
            ),
            verified_spot_markets={
                "binance": ("BTC/USDT", "ETH/USDT"),
                "kraken": ("BTC/USDT", "ETH/USDT"),
            },
        )
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0.001")),
            min_profit_percent=Decimal("0"),
        )
        opps = engine.scan_snapshot(snapshot, quote_amount=Decimal("1000"), now=t)
        assert len(opps) == 4
        assert all(o.is_mathematically_profitable is False for o in opps)
        assert all(o.execution_eligibility == "rejected" for o in opps)
        assert all(any("DUPLICATE_ORDER_BOOK" in r for r in o.rejection_reasons) for o in opps)


class TestStrictCapitalBalanceValidation:
    @pytest.mark.parametrize(
        "bad_balances",
        [
            "not-a-mapping",
            {"binance": "not-a-mapping", "kraken": {"BTC": Decimal("1")}},
            {"binance": {"USDT": Decimal("-100")}, "kraken": {"BTC": Decimal("1")}},
            {"binance": {"USDT": Decimal("NaN")}, "kraken": {"BTC": Decimal("1")}},
            {"binance": {"USDT": Decimal("Infinity")}, "kraken": {"BTC": Decimal("1")}},
            {"binance": {"USDT": Decimal("-Infinity")}, "kraken": {"BTC": Decimal("1")}},
            {"binance": {"USDT": "not-a-number"}, "kraken": {"BTC": Decimal("1")}},
            {"binance": {"USDT": True}, "kraken": {"BTC": Decimal("1")}},
            {"binance": {"USDT": None}, "kraken": {"BTC": Decimal("1")}},
        ],
    )
    def test_malformed_or_invalid_capital_balances_never_crash_or_approve(
        self, bad_balances: object
    ) -> None:
        t = _now()
        buy_book = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t)
        sell_book = _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]], t)
        c = _complete_constraints()
        engine = CrossExchangeArbitrageEngine(
            fee_schedule=FeeSchedule(default_taker_fee=Decimal("0.001")),
            min_profit_percent=Decimal("0.30"),
        )
        opp = engine.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=buy_book,
            sell_book=sell_book,
            quote_amount=Decimal("9000"),
            buy_constraints=c,
            sell_constraints=c,
            available_balances=bad_balances,  # type: ignore[arg-type]
            now=t,
        )
        assert opp.capital_availability_status == "unverified"
        assert opp.execution_eligibility != "eligible"
        assert any("INVALID_CAPITAL_BALANCE" in r for r in opp.rejection_reasons)
