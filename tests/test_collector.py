"""Offline unit tests for MarketDataCollector, SnapshotStorage, and structured logging."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from app.data.collector import DEFAULT_SYMBOLS, MarketDataCollector
from app.data.models import ExchangeStatus
from app.data.storage import SnapshotStorage
from app.data.validator import MarketDataValidator
from app.exchanges.factory import create_exchange
from app.logging_config import StructuredJsonFormatter, redact_sensitive_fields


class RequestTimeout(Exception):
    """Mock CCXT RequestTimeout."""


class RateLimitExceeded(Exception):
    """Mock CCXT RateLimitExceeded."""


class ExchangeNotAvailable(Exception):
    """Mock CCXT ExchangeNotAvailable."""


class BadSymbol(Exception):
    """Mock CCXT BadSymbol."""


def _ref_now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _mock_ccxt_client(
    *,
    now: datetime,
    tickers: dict[str, Any] | None = None,
    order_books: dict[str, Any] | None = None,
    time_error: Exception | None = None,
) -> MagicMock:
    now_ms = int(now.timestamp() * 1000)
    default_tickers = {
        "BTC/USDT": {
            "symbol": "BTC/USDT",
            "bid": 65000.1,
            "ask": 65001.2,
            "last": 65000.5,
            "baseVolume": 120.5,
            "timestamp": now_ms,
        },
        "ETH/USDT": {
            "symbol": "ETH/USDT",
            "bid": 3200.0,
            "ask": 3201.0,
            "last": 3200.5,
            "baseVolume": 850.0,
            "timestamp": now_ms,
        },
    }
    default_books = {
        "BTC/USDT": {
            "bids": [[65000.1, 1.5], [64999.0, 2.0]],
            "asks": [[65001.2, 1.2], [65002.0, 3.0]],
            "timestamp": now_ms,
        },
        "ETH/USDT": {
            "bids": [[3200.0, 4.0], [3199.5, 5.0]],
            "asks": [[3201.0, 3.5], [3201.5, 6.0]],
            "timestamp": now_ms,
        },
    }

    t_map = default_tickers if tickers is None else tickers
    b_map = default_books if order_books is None else order_books

    client = MagicMock()
    client.enableRateLimit = True

    if time_error is not None:
        client.fetch_time.side_effect = time_error
    else:
        client.fetch_time.return_value = now_ms

    def _fetch_ticker(symbol: str) -> Any:
        val = t_map[symbol]
        if isinstance(val, Exception):
            raise val
        return val

    def _fetch_book(symbol: str, limit: int = 20) -> Any:
        val = b_map[symbol]
        if isinstance(val, Exception):
            raise val
        return val

    client.fetch_ticker.side_effect = _fetch_ticker
    client.fetch_order_book.side_effect = _fetch_book
    return client


class TestHappyPathCollection:
    def test_collects_btc_and_eth_tickers_and_order_books(self) -> None:
        now = _ref_now()
        binance = create_exchange("binance", client=_mock_ccxt_client(now=now))
        kraken = create_exchange("kraken", client=_mock_ccxt_client(now=now))
        collector = MarketDataCollector(
            [binance, kraken],
            validator=MarketDataValidator(max_age_seconds=15),
        )

        snapshot = collector.collect_once(now=now)

        assert snapshot.is_complete is True
        assert snapshot.has_errors is False
        assert snapshot.symbols == DEFAULT_SYMBOLS
        assert len(snapshot.tickers) == 4
        assert len(snapshot.order_books) == 4
        assert len(snapshot.exchange_statuses) == 2
        assert {t.exchange for t in snapshot.tickers} == {"binance", "kraken"}
        assert {t.symbol for t in snapshot.tickers} == {"BTC/USDT", "ETH/USDT"}
        assert all(s.connected for s in snapshot.exchange_statuses)


class TestErrorClassificationAndResilience:
    def test_handles_timeout_rate_limit_and_unsupported_symbol(self) -> None:
        now = _ref_now()
        client = _mock_ccxt_client(
            now=now,
            tickers={
                "BTC/USDT": RequestTimeout("Request timed out"),
                "ETH/USDT": RateLimitExceeded("429 rate limit exceeded"),
            },
            order_books={
                "BTC/USDT": BadSymbol("Exchange does not have market symbol BTC/USDT"),
                "ETH/USDT": ExchangeNotAvailable("Exchange on maintenance"),
            },
        )
        adapter = create_exchange("binance", client=client)
        collector = MarketDataCollector(
            [adapter],
            validator=MarketDataValidator(max_age_seconds=15),
        )

        snapshot = collector.collect_once(now=now)

        assert snapshot.tickers == ()
        assert snapshot.order_books == ()
        assert snapshot.is_complete is False
        codes = {e.code for e in snapshot.errors}
        assert codes == {
            "NETWORK_TIMEOUT",
            "RATE_LIMIT",
            "UNSUPPORTED_SYMBOL",
            "EXCHANGE_DOWNTIME",
        }

    def test_exchange_downtime_skips_unreachable_exchange_without_crashing(self) -> None:
        now = _ref_now()
        down_adapter = create_exchange(
            "binance",
            client=_mock_ccxt_client(now=now, time_error=ExchangeNotAvailable("503 down")),
        )
        healthy_adapter = create_exchange("kraken", client=_mock_ccxt_client(now=now))
        collector = MarketDataCollector(
            [down_adapter, healthy_adapter],
            validator=MarketDataValidator(max_age_seconds=15),
        )

        snapshot = collector.collect_once(now=now)

        assert len(snapshot.tickers) == 2
        assert len(snapshot.order_books) == 2
        assert all(t.exchange == "kraken" for t in snapshot.tickers)
        assert len(snapshot.errors) == 1
        assert snapshot.errors[0].exchange == "binance"
        assert snapshot.errors[0].code == "EXCHANGE_DOWNTIME"

    def test_rejects_malformed_and_missing_fields(self) -> None:
        now = _ref_now()
        now_ms = int(now.timestamp() * 1000)
        client = _mock_ccxt_client(
            now=now,
            tickers={
                "BTC/USDT": {
                    "symbol": "BTC/USDT",
                    "bid": None,
                    "ask": 65001.0,
                    "last": 65000.5,
                    "baseVolume": 10.0,
                    "timestamp": now_ms,
                },
                "ETH/USDT": "not-a-dict",
            },
            order_books={
                "BTC/USDT": "not-a-dict",
                "ETH/USDT": {
                    "bids": [["bad-price", "1.0"]],
                    "asks": [[3201.0, 1.0]],
                    "timestamp": now_ms,
                },
            },
        )
        adapter = create_exchange("binance", client=client)
        collector = MarketDataCollector(
            [adapter],
            validator=MarketDataValidator(max_age_seconds=15),
        )

        snapshot = collector.collect_once(now=now)

        assert snapshot.tickers == ()
        assert snapshot.order_books == ()
        assert len(snapshot.errors) == 4
        assert any(e.code == "MALFORMED_DATA" for e in snapshot.errors)
        assert any(e.code == "CONNECTION_ERROR" for e in snapshot.errors)


class TestValidationRejection:
    def test_rejects_stale_data_and_empty_order_books(self) -> None:
        now = _ref_now()
        now_ms = int(now.timestamp() * 1000)
        stale_ms = int((now - timedelta(seconds=30)).timestamp() * 1000)

        client = _mock_ccxt_client(
            now=now,
            tickers={
                "BTC/USDT": {
                    "symbol": "BTC/USDT",
                    "bid": 65000.0,
                    "ask": 65001.0,
                    "last": 65000.5,
                    "baseVolume": 100.0,
                    "timestamp": stale_ms,
                },
                "ETH/USDT": {
                    "symbol": "ETH/USDT",
                    "bid": 3200.0,
                    "ask": 3201.0,
                    "last": 3200.5,
                    "baseVolume": 50.0,
                    "timestamp": now_ms,
                },
            },
            order_books={
                "BTC/USDT": {"bids": [], "asks": [], "timestamp": now_ms},
                "ETH/USDT": {
                    "bids": [[3200.0, 2.0]],
                    "asks": [[3201.0, 2.0]],
                    "timestamp": now_ms,
                },
            },
        )
        adapter = create_exchange("binance", client=client)
        collector = MarketDataCollector(
            [adapter],
            validator=MarketDataValidator(max_age_seconds=15),
        )

        snapshot = collector.collect_once(now=now)

        assert len(snapshot.tickers) == 1
        assert snapshot.tickers[0].symbol == "ETH/USDT"
        assert len(snapshot.order_books) == 1
        assert snapshot.order_books[0].symbol == "ETH/USDT"
        assert len(snapshot.errors) == 2
        assert all(e.code == "VALIDATION_FAILED" for e in snapshot.errors)
        all_issues = " ".join(i for e in snapshot.errors for i in e.issues)
        assert "STALE_DATA" in all_issues
        assert "EMPTY_ORDER_BOOK" in all_issues

    def test_rejects_crossed_and_unsorted_order_book(self) -> None:
        now = _ref_now()
        now_ms = int(now.timestamp() * 1000)
        client = _mock_ccxt_client(
            now=now,
            order_books={
                "BTC/USDT": {
                    "bids": [[65005.0, 1.0]],
                    "asks": [[65001.0, 1.0]],
                    "timestamp": now_ms,
                },
                "ETH/USDT": {
                    "bids": [[3199.0, 1.0], [3200.0, 1.0]],
                    "asks": [[3202.0, 1.0], [3201.0, 1.0]],
                    "timestamp": now_ms,
                },
            },
        )
        adapter = create_exchange("kraken", client=client)
        collector = MarketDataCollector(
            [adapter],
            validator=MarketDataValidator(max_age_seconds=15),
        )

        snapshot = collector.collect_once(now=now)

        assert snapshot.order_books == ()
        codes = {e.code for e in snapshot.errors}
        assert codes == {"MALFORMED_DATA", "VALIDATION_FAILED"}


class TestSnapshotStorageAndLogging:
    def test_saves_and_reloads_snapshot_preserving_decimals_and_timestamps(
        self, tmp_path: Path
    ) -> None:
        now = _ref_now()
        adapter = create_exchange("binance", client=_mock_ccxt_client(now=now))
        collector = MarketDataCollector(
            [adapter],
            validator=MarketDataValidator(max_age_seconds=15),
        )
        snapshot = collector.collect_once(now=now)

        storage = SnapshotStorage(tmp_path / "snapshots")
        saved_path = storage.save_snapshot(snapshot)
        assert saved_path.is_file()

        raw_json = json.loads(saved_path.read_text(encoding="utf-8"))
        assert raw_json["exchanges"] == ["binance"]
        assert raw_json["tickers"][0]["bid"] == "65000.1"

        reloaded = storage.load_snapshot(saved_path)
        assert reloaded.collected_at == snapshot.collected_at
        assert reloaded.tickers[0].bid == Decimal("65000.1")
        assert reloaded.order_books[0].exchange == "binance"
        assert reloaded.order_books[0].timestamp.tzinfo == timezone.utc

    def test_structured_json_formatter_redacts_secrets(self) -> None:
        sanitized = redact_sensitive_fields(
            {
                "exchange": "binance",
                "apiKey": "should-never-appear",
                "nested": {"secret": "top-secret", "symbol": "BTC/USDT"},
            }
        )
        assert sanitized["exchange"] == "binance"
        assert sanitized["apiKey"] == "[REDACTED]"
        assert sanitized["nested"]["secret"] == "[REDACTED]"
        assert sanitized["nested"]["symbol"] == "BTC/USDT"

        formatter = StructuredJsonFormatter()
        record = logging.LogRecord(
            name="arbix_ai.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Test event",
            args=(),
            exc_info=None,
        )
        record.api_key = "hidden"
        record.exchange = "kraken"

        parsed = json.loads(formatter.format(record))
        assert parsed["message"] == "Test event"
        assert parsed["context"]["api_key"] == "[REDACTED]"
        assert parsed["context"]["exchange"] == "kraken"
