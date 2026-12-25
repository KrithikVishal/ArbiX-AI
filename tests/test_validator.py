"""Unit tests for strict market data validation routines."""

from datetime import datetime, timedelta, timezone

import pytest

from app.data.models import MarketTicker, OrderBookSnapshot
from app.data.validator import MarketDataValidationError, MarketDataValidator


def _ref_now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _valid_ticker(ts: datetime | None = None, **overrides: object) -> MarketTicker:
    data: dict[str, object] = {
        "exchange": "binance",
        "symbol": "BTC/USDT",
        "bid": "65000",
        "ask": "65001",
        "last": "65000.5",
        "volume": "100",
        "timestamp": ts or _ref_now(),
    }
    data.update(overrides)
    return MarketTicker(**data)  # type: ignore[arg-type]


class TestRawTickerValidation:
    def test_detects_missing_bid_and_ask(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        result = validator.validate_raw_ticker(
            {
                "exchange": "binance",
                "symbol": "BTC/USDT",
                "bid": None,
                "ask": None,
                "last": "65000",
                "volume": "10",
                "timestamp": _ref_now(),
            },
            now=_ref_now(),
        )
        codes = {issue.code for issue in result.issues}
        assert result.is_valid is False
        assert "MISSING_BID" in codes
        assert "MISSING_ASK" in codes

    def test_detects_invalid_prices_and_crossed_book(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        res_invalid = validator.validate_raw_ticker(
            {
                "exchange": "binance",
                "symbol": "BTC/USDT",
                "bid": "-5",
                "ask": "NaN",
                "last": "0",
                "volume": "-1",
                "timestamp": _ref_now(),
            },
            now=_ref_now(),
        )
        codes = {issue.code for issue in res_invalid.issues}
        assert res_invalid.is_valid is False
        assert "INVALID_PRICE" in codes
        assert "INVALID_VOLUME" in codes

        res_crossed = validator.validate_raw_ticker(
            {
                "exchange": "binance",
                "symbol": "BTC/USDT",
                "bid": "65010",
                "ask": "65000",
                "last": "65005",
                "volume": "5",
                "timestamp": _ref_now(),
            },
            now=_ref_now(),
        )
        assert res_crossed.is_valid is False
        assert any(i.code == "CROSSED_BOOK" for i in res_crossed.issues)


class TestTimestampAndStaleness:
    def test_rejects_stale_ticker(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        stale_ts = _ref_now() - timedelta(seconds=20)
        ticker = _valid_ticker(ts=stale_ts)

        result = validator.validate_ticker(ticker, now=_ref_now())
        assert result.is_valid is False
        assert any(i.code == "STALE_DATA" for i in result.issues)

        with pytest.raises(MarketDataValidationError, match="STALE_DATA"):
            validator.assert_valid_ticker(ticker, now=_ref_now())

    def test_rejects_future_timestamp_beyond_skew(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15, max_future_skew_seconds=2)
        future_ts = _ref_now() + timedelta(seconds=10)
        ticker = _valid_ticker(ts=future_ts)

        result = validator.validate_ticker(ticker, now=_ref_now())
        assert result.is_valid is False
        assert any(i.code == "FUTURE_TIMESTAMP" for i in result.issues)

    def test_rejects_missing_or_naive_timestamp(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        assert any(
            i.code == "MISSING_TIMESTAMP"
            for i in validator.validate_timestamp(None, now=_ref_now())
        )
        naive = datetime(2026, 12, 25, 12, 0, 0)
        assert any(
            i.code == "INVALID_TIMESTAMP"
            for i in validator.validate_timestamp(naive, now=_ref_now())
        )


class TestOrderBookValidation:
    def test_valid_order_book_passes(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        book = OrderBookSnapshot(
            exchange="binance",
            symbol="BTC/USDT",
            bids=[["65000", "1.0"], ["64999", "2.0"]],
            asks=[["65001", "1.0"], ["65002", "2.0"]],
            timestamp=_ref_now(),
        )
        result = validator.validate_order_book(book, now=_ref_now())
        assert result.is_valid is True
        assert result.issues == ()

    def test_detects_empty_order_book_sides(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        book = OrderBookSnapshot(
            exchange="binance",
            symbol="BTC/USDT",
            bids=[],
            asks=[],
            timestamp=_ref_now(),
        )
        result = validator.validate_order_book(book, now=_ref_now())
        assert result.is_valid is False
        empty_issues = [i for i in result.issues if i.code == "EMPTY_ORDER_BOOK"]
        assert len(empty_issues) == 2

        with pytest.raises(MarketDataValidationError, match="EMPTY_ORDER_BOOK"):
            validator.assert_valid_order_book(book, now=_ref_now())

    def test_detects_duplicate_and_unsorted_levels(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        book = OrderBookSnapshot(
            exchange="binance",
            symbol="BTC/USDT",
            bids=[["64999", "1.0"], ["65000", "2.0"], ["65000", "0.5"]],
            asks=[["65002", "1.0"], ["65001", "1.5"], ["65001", "0.5"]],
            timestamp=_ref_now(),
        )
        result = validator.validate_order_book(book, now=_ref_now())
        codes = {i.code for i in result.issues}
        assert result.is_valid is False
        assert "DUPLICATE_LEVEL" in codes
        assert "INCONSISTENT_ORDER" in codes


class TestBatchDuplicateAndInconsistencyHandling:
    def test_detects_exact_duplicate_ticker(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        t1 = _valid_ticker()
        t2 = _valid_ticker()
        result = validator.validate_ticker_batch([t1, t2], now=_ref_now())
        assert result.is_valid is False
        assert any(i.code == "DUPLICATE_DATA" for i in result.issues)

    def test_detects_conflicting_duplicate_ticker(self) -> None:
        validator = MarketDataValidator(max_age_seconds=15)
        t1 = _valid_ticker(bid="65000", ask="65001", last="65000.5")
        t2 = _valid_ticker(bid="65002", ask="65003", last="65002.5")
        result = validator.validate_ticker_batch([t1, t2], now=_ref_now())
        assert result.is_valid is False
        assert any(i.code == "INCONSISTENT_DUPLICATE" for i in result.issues)
