"""Unit tests for market data models and mocked exchange adapter initialization."""

from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from app.data.models import ExchangeStatus, MarketTicker, OrderBookLevel, OrderBookSnapshot
from app.exchanges.base import BinanceAdapter, ExchangeConnectionError, KrakenAdapter
from app.exchanges.factory import ExchangeFactory, create_exchange


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TestMarketTicker:
    def test_valid_ticker_normalizes_fields_and_uses_decimal(self) -> None:
        now = _utc_now()
        ticker = MarketTicker(
            exchange="Binance",
            symbol="btc/usdt",
            bid="65000.10",
            ask="65001.20",
            last="65000.50",
            volume="1234.567",
            timestamp=now,
        )
        assert ticker.exchange == "binance"
        assert ticker.symbol == "BTC/USDT"
        assert ticker.bid == Decimal("65000.10")
        assert ticker.ask == Decimal("65001.20")
        assert ticker.last == Decimal("65000.50")
        assert ticker.volume == Decimal("1234.567")
        assert ticker.timestamp.tzinfo == timezone.utc

    def test_accepts_unix_millisecond_timestamp(self) -> None:
        ticker = MarketTicker(
            exchange="kraken",
            symbol="ETH/USDT",
            bid=3200,
            ask=3201,
            last=3200.5,
            volume=50,
            timestamp=1735120000000,
        )
        assert ticker.timestamp.tzinfo == timezone.utc

    @pytest.mark.parametrize("bad_price", [-1, 0, "NaN", "Infinity", None, True])
    def test_rejects_invalid_prices(self, bad_price: object) -> None:
        with pytest.raises(ValidationError):
            MarketTicker(
                exchange="binance",
                symbol="BTC/USDT",
                bid=bad_price,  # type: ignore[arg-type]
                ask=65001,
                last=65000,
                volume=10,
                timestamp=_utc_now(),
            )

    def test_rejects_negative_volume(self) -> None:
        with pytest.raises(ValidationError):
            MarketTicker(
                exchange="binance",
                symbol="BTC/USDT",
                bid=65000,
                ask=65001,
                last=65000.5,
                volume=-1,
                timestamp=_utc_now(),
            )

    def test_rejects_crossed_bid_ask(self) -> None:
        with pytest.raises(ValidationError, match="Crossed ticker"):
            MarketTicker(
                exchange="binance",
                symbol="BTC/USDT",
                bid=65010,
                ask=65000,
                last=65005,
                volume=10,
                timestamp=_utc_now(),
            )

    def test_rejects_naive_timestamp(self) -> None:
        naive = datetime(2026, 12, 25, 10, 0, 0)
        with pytest.raises(ValidationError, match="timezone-aware"):
            MarketTicker(
                exchange="binance",
                symbol="BTC/USDT",
                bid=65000,
                ask=65001,
                last=65000.5,
                volume=10,
                timestamp=naive,
            )


class TestOrderBookSnapshot:
    def test_valid_order_book(self) -> None:
        book = OrderBookSnapshot(
            exchange="Binance",
            symbol="btc/usdt",
            bids=[["65000", "1.5"], ["64999", "2.0"]],
            asks=[["65001", "1.2"], ["65002", "3.0"]],
            timestamp=_utc_now(),
        )
        assert book.exchange == "binance"
        assert book.symbol == "BTC/USDT"
        assert book.best_bid == Decimal("65000")
        assert book.best_ask == Decimal("65001")
        assert isinstance(book.bids[0], OrderBookLevel)

    def test_rejects_crossed_order_book(self) -> None:
        with pytest.raises(ValidationError, match="Crossed order book"):
            OrderBookSnapshot(
                exchange="kraken",
                symbol="BTC/USDT",
                bids=[["65005", "1.0"]],
                asks=[["65001", "1.0"]],
                timestamp=_utc_now(),
            )

    def test_rejects_negative_level_price(self) -> None:
        with pytest.raises(ValidationError):
            OrderBookSnapshot(
                exchange="binance",
                symbol="BTC/USDT",
                bids=[["-100", "1.0"]],
                asks=[["65001", "1.0"]],
                timestamp=_utc_now(),
            )

    def test_rejects_negative_level_quantity(self) -> None:
        with pytest.raises(ValidationError):
            OrderBookSnapshot(
                exchange="binance",
                symbol="BTC/USDT",
                bids=[["65000", "-1.0"]],
                asks=[["65001", "1.0"]],
                timestamp=_utc_now(),
            )


class TestExchangeStatusAndFactory:
    def test_exchange_status_defaults(self) -> None:
        status = ExchangeStatus(exchange="Kraken", connected=True, latency_ms="42.5")
        assert status.exchange == "kraken"
        assert status.connected is True
        assert status.rate_limit_enabled is True
        assert status.latency_ms == Decimal("42.5")
        assert status.checked_at.tzinfo == timezone.utc

    def test_factory_creates_binance_and_kraken_with_mocked_clients(self) -> None:
        mock_binance = MagicMock()
        mock_binance.enableRateLimit = False
        mock_kraken = MagicMock()
        mock_kraken.enableRateLimit = True

        binance = create_exchange("binance", client=mock_binance)
        kraken = create_exchange("kraken", client=mock_kraken)

        assert isinstance(binance, BinanceAdapter)
        assert isinstance(kraken, KrakenAdapter)
        assert binance.name == "binance"
        assert kraken.name == "kraken"
        # Adapter enforces rate limiting even when client passed False.
        assert mock_binance.enableRateLimit is True

    def test_factory_rejects_unsupported_exchange(self) -> None:
        factory = ExchangeFactory()
        with pytest.raises(ValueError, match="Unsupported exchange"):
            factory.create("unknown_exchange")

    def test_adapter_rejects_credentials_in_extra_options(self) -> None:
        with pytest.raises(ValueError, match="Credentials are forbidden"):
            create_exchange(
                "binance",
                client=MagicMock(),
                extra_options={"apiKey": "secret-key"},
            )

    def test_adapter_fetch_ticker_and_order_book_with_mock(self) -> None:
        now_ms = int(_utc_now().timestamp() * 1000)
        mock_client = SimpleNamespace(
            enableRateLimit=True,
            fetch_ticker=lambda symbol: {
                "symbol": symbol,
                "bid": 65000.0,
                "ask": 65001.0,
                "last": 65000.5,
                "baseVolume": 250.0,
                "timestamp": now_ms,
            },
            fetch_order_book=lambda symbol, limit=20: {
                "bids": [[65000.0, 1.0], [64999.0, 2.0]],
                "asks": [[65001.0, 1.5], [65002.0, 2.5]],
                "timestamp": now_ms,
            },
            fetch_time=lambda: now_ms,
            close=lambda: None,
        )

        adapter = create_exchange("binance", client=mock_client)
        ticker = adapter.fetch_ticker("BTC/USDT")
        book = adapter.fetch_order_book("BTC/USDT", limit=5)
        status = adapter.check_connectivity()

        assert ticker.bid == Decimal("65000.0")
        assert book.best_ask == Decimal("65001.0")
        assert status.connected is True
        assert status.rate_limit_enabled is True
        adapter.close()

    def test_adapter_handles_connection_failure_gracefully(self) -> None:
        failing_client = MagicMock()
        failing_client.enableRateLimit = True
        failing_client.fetch_time.side_effect = RuntimeError("Network unreachable")
        failing_client.fetch_ticker.side_effect = RuntimeError("Timeout")

        adapter = create_exchange("kraken", client=failing_client)
        status = adapter.check_connectivity()

        assert status.connected is False
        assert "unreachable" in status.message.lower()

        with pytest.raises(ExchangeConnectionError, match="Timeout"):
            adapter.fetch_ticker("BTC/USDT")
