"""Public market-data collector for ArbiX AI.

Reuses the existing ExchangeAdapter interface, Pydantic market models, and
MarketDataValidator. Invalid, stale, empty, malformed, or failed responses
are explicitly recorded as errors and never returned as valid market data.

Security guarantees:
- Public market-data endpoints ONLY.
- No API credentials, wallet keys, order placement, or withdrawals.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings, get_settings
from app.data.models import ExchangeStatus, MarketTicker, OrderBookSnapshot
from app.data.validator import MarketDataValidator
from app.exchanges.base import (
    ExchangeAdapter,
    ExchangeConnectionError,
    ExchangeRateLimitError,
    ExchangeTimeoutError,
    ExchangeUnavailableError,
    UnsupportedSymbolError,
)
from app.exchanges.factory import ExchangeFactory

DEFAULT_SYMBOLS: tuple[str, ...] = ("BTC/USDT", "ETH/USDT")
DEFAULT_TRIANGULAR_SYMBOLS: tuple[str, ...] = (
    "BTC/USDT",
    "ETH/USDT",
    "ETH/BTC",
    "BNB/USDT",
    "BNB/BTC",
)

CollectionErrorCode = Literal[
    "NETWORK_TIMEOUT",
    "RATE_LIMIT",
    "EXCHANGE_DOWNTIME",
    "UNSUPPORTED_SYMBOL",
    "CONNECTION_ERROR",
    "MALFORMED_DATA",
    "VALIDATION_FAILED",
]


class CollectionError(BaseModel):
    """Structured record of a failed or rejected market-data fetch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange: str
    symbol: str
    data_type: Literal["ticker", "order_book", "connectivity"]
    code: CollectionErrorCode
    message: str
    issues: tuple[str, ...] = Field(default_factory=tuple)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CollectionSnapshot(BaseModel):
    """Validated result of a single public market-data collection cycle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    exchanges: tuple[str, ...]
    symbols: tuple[str, ...]
    exchange_statuses: tuple[ExchangeStatus, ...] = Field(default_factory=tuple)
    tickers: tuple[MarketTicker, ...] = Field(default_factory=tuple)
    order_books: tuple[OrderBookSnapshot, ...] = Field(default_factory=tuple)
    errors: tuple[CollectionError, ...] = Field(default_factory=tuple)
    verified_spot_markets: dict[str, tuple[str, ...]] | None = Field(
        default=None,
        description=(
            "Per-exchange tuples of positively verified spot symbols from adapter metadata. "
            "None indicates spot verification metadata was not collected."
        ),
    )

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    @property
    def is_complete(self) -> bool:
        expected = len(self.exchanges) * len(self.symbols)
        return (
            not self.errors
            and len(self.tickers) == expected
            and len(self.order_books) == expected
        )


def _map_exchange_error_code(exc: ExchangeConnectionError) -> CollectionErrorCode:
    if isinstance(exc, ExchangeTimeoutError):
        return "NETWORK_TIMEOUT"
    if isinstance(exc, ExchangeRateLimitError):
        return "RATE_LIMIT"
    if isinstance(exc, ExchangeUnavailableError):
        return "EXCHANGE_DOWNTIME"
    if isinstance(exc, UnsupportedSymbolError):
        return "UNSUPPORTED_SYMBOL"
    return "CONNECTION_ERROR"


class MarketDataCollector:
    """Collects and validates public tickers and order books across exchanges.

    Uses synchronous collection over the existing ``ExchangeAdapter`` interface
    with CCXT rate limiting enabled. This keeps execution deterministic, avoids
    adding a parallel async CCXT stack, and isolates per-exchange / per-symbol
    failures so one error never crashes the collector.
    """

    def __init__(
        self,
        adapters: Sequence[ExchangeAdapter],
        *,
        validator: MarketDataValidator | None = None,
        symbols: Sequence[str] = DEFAULT_SYMBOLS,
        order_book_limit: int = 20,
        filter_by_exchange_markets: bool = False,
        discover_markets: bool = False,
        require_spot_verification: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        if order_book_limit <= 0:
            raise ValueError("order_book_limit must be a positive integer.")
        normalized_symbols = tuple(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
        if not normalized_symbols:
            raise ValueError("At least one trading symbol must be specified.")

        self._adapters: tuple[ExchangeAdapter, ...] = tuple(adapters)
        self._symbols: tuple[str, ...] = normalized_symbols
        self._order_book_limit = order_book_limit
        self._filter_by_exchange_markets = filter_by_exchange_markets
        self._discover_markets = discover_markets
        self._require_spot_verification = require_spot_verification
        self._validator = validator or MarketDataValidator()
        self._logger = logger or logging.getLogger("arbix_ai.collector")

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        exchange_names: Sequence[str] = ("binance", "kraken"),
        factory: ExchangeFactory | None = None,
        symbols: Sequence[str] = DEFAULT_SYMBOLS,
        order_book_limit: int = 20,
        filter_by_exchange_markets: bool = False,
        discover_markets: bool = False,
        require_spot_verification: bool = False,
        logger: logging.Logger | None = None,
    ) -> "MarketDataCollector":
        """Create a collector configured from validated Settings."""
        cfg = settings or get_settings()
        exc_factory = factory or ExchangeFactory()
        log = logger or logging.getLogger("arbix_ai.collector")

        adapters: list[ExchangeAdapter] = []
        for name in exchange_names:
            try:
                adapters.append(exc_factory.create(name))
            except Exception as exc:
                log.error(
                    "Failed to initialize exchange adapter",
                    extra={"event": "adapter_init_failed", "exchange": name, "error": str(exc)},
                )

        validator = MarketDataValidator(max_age_seconds=cfg.MAX_MARKET_DATA_AGE_SECONDS)
        return cls(
            adapters,
            validator=validator,
            symbols=symbols,
            order_book_limit=order_book_limit,
            filter_by_exchange_markets=filter_by_exchange_markets,
            discover_markets=discover_markets,
            require_spot_verification=require_spot_verification,
            logger=log,
        )

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    @property
    def exchange_names(self) -> tuple[str, ...]:
        return tuple(adapter.name for adapter in self._adapters)

    def collect_ticker(
        self,
        adapter: ExchangeAdapter,
        symbol: str,
        *,
        now: datetime | None = None,
    ) -> tuple[MarketTicker | None, CollectionError | None]:
        """Fetch and strictly validate a single public ticker."""
        try:
            ticker = adapter.fetch_ticker(symbol)
        except ExchangeConnectionError as exc:
            code = _map_exchange_error_code(exc)
            err = CollectionError(
                exchange=adapter.name,
                symbol=symbol,
                data_type="ticker",
                code=code,
                message=str(exc),
            )
            self._logger.warning(
                "Ticker fetch failed",
                extra={
                    "event": "ticker_fetch_failed",
                    "exchange": adapter.name,
                    "symbol": symbol,
                    "error_code": code,
                    "error": str(exc),
                },
            )
            return None, err
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            err = CollectionError(
                exchange=adapter.name,
                symbol=symbol,
                data_type="ticker",
                code="MALFORMED_DATA",
                message=f"Malformed ticker data from {adapter.name} for {symbol}: {exc}",
            )
            self._logger.warning(
                "Malformed ticker rejected",
                extra={
                    "event": "ticker_malformed",
                    "exchange": adapter.name,
                    "symbol": symbol,
                    "error": str(exc),
                },
            )
            return None, err
        except Exception as exc:
            err = CollectionError(
                exchange=adapter.name,
                symbol=symbol,
                data_type="ticker",
                code="CONNECTION_ERROR",
                message=f"Unexpected ticker error from {adapter.name} for {symbol}: {exc}",
            )
            self._logger.error(
                "Unexpected ticker error",
                extra={
                    "event": "ticker_unexpected_error",
                    "exchange": adapter.name,
                    "symbol": symbol,
                    "error": str(exc),
                },
            )
            return None, err

        validation = self._validator.validate_ticker(ticker, now=now)
        if not validation.is_valid:
            err = CollectionError(
                exchange=adapter.name,
                symbol=symbol,
                data_type="ticker",
                code="VALIDATION_FAILED",
                message=f"Ticker validation failed for {adapter.name} {symbol}.",
                issues=tuple(validation.error_messages),
            )
            self._logger.warning(
                "Invalid ticker rejected",
                extra={
                    "event": "ticker_validation_failed",
                    "exchange": adapter.name,
                    "symbol": symbol,
                    "issues": list(validation.error_messages),
                },
            )
            return None, err

        self._logger.info(
            "Collected valid ticker",
            extra={
                "event": "ticker_collected",
                "exchange": ticker.exchange,
                "symbol": ticker.symbol,
                "bid": str(ticker.bid),
                "ask": str(ticker.ask),
                "timestamp": ticker.timestamp.isoformat(),
            },
        )
        return ticker, None

    def collect_order_book(
        self,
        adapter: ExchangeAdapter,
        symbol: str,
        *,
        now: datetime | None = None,
    ) -> tuple[OrderBookSnapshot | None, CollectionError | None]:
        """Fetch and strictly validate a single public order book snapshot."""
        try:
            order_book = adapter.fetch_order_book(symbol, limit=self._order_book_limit)
        except ExchangeConnectionError as exc:
            code = _map_exchange_error_code(exc)
            err = CollectionError(
                exchange=adapter.name,
                symbol=symbol,
                data_type="order_book",
                code=code,
                message=str(exc),
            )
            self._logger.warning(
                "Order book fetch failed",
                extra={
                    "event": "order_book_fetch_failed",
                    "exchange": adapter.name,
                    "symbol": symbol,
                    "error_code": code,
                    "error": str(exc),
                },
            )
            return None, err
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            err = CollectionError(
                exchange=adapter.name,
                symbol=symbol,
                data_type="order_book",
                code="MALFORMED_DATA",
                message=f"Malformed order book data from {adapter.name} for {symbol}: {exc}",
            )
            self._logger.warning(
                "Malformed order book rejected",
                extra={
                    "event": "order_book_malformed",
                    "exchange": adapter.name,
                    "symbol": symbol,
                    "error": str(exc),
                },
            )
            return None, err
        except Exception as exc:
            err = CollectionError(
                exchange=adapter.name,
                symbol=symbol,
                data_type="order_book",
                code="CONNECTION_ERROR",
                message=f"Unexpected order book error from {adapter.name} for {symbol}: {exc}",
            )
            self._logger.error(
                "Unexpected order book error",
                extra={
                    "event": "order_book_unexpected_error",
                    "exchange": adapter.name,
                    "symbol": symbol,
                    "error": str(exc),
                },
            )
            return None, err

        validation = self._validator.validate_order_book(order_book, now=now)
        if not validation.is_valid:
            err = CollectionError(
                exchange=adapter.name,
                symbol=symbol,
                data_type="order_book",
                code="VALIDATION_FAILED",
                message=f"Order book validation failed for {adapter.name} {symbol}.",
                issues=tuple(validation.error_messages),
            )
            self._logger.warning(
                "Invalid order book rejected",
                extra={
                    "event": "order_book_validation_failed",
                    "exchange": adapter.name,
                    "symbol": symbol,
                    "issues": list(validation.error_messages),
                },
            )
            return None, err

        self._logger.info(
            "Collected valid order book",
            extra={
                "event": "order_book_collected",
                "exchange": order_book.exchange,
                "symbol": order_book.symbol,
                "bid_levels": len(order_book.bids),
                "ask_levels": len(order_book.asks),
                "timestamp": order_book.timestamp.isoformat(),
            },
        )
        return order_book, None

    def collect_once(
        self,
        *,
        now: datetime | None = None,
        check_connectivity: bool = True,
    ) -> CollectionSnapshot:
        """Execute one full collection cycle across all configured exchanges and symbols."""
        collected_at = now.astimezone(timezone.utc) if now else datetime.now(timezone.utc)
        tickers: list[MarketTicker] = []
        order_books: list[OrderBookSnapshot] = []
        statuses: list[ExchangeStatus] = []
        errors: list[CollectionError] = []
        verified_spot_markets: dict[str, tuple[str, ...]] = {}

        for adapter in self._adapters:
            if check_connectivity:
                try:
                    status = adapter.check_connectivity()
                except Exception as exc:
                    status = ExchangeStatus(
                        exchange=adapter.name,
                        connected=False,
                        message=f"Connectivity check failed: {exc}",
                    )
                statuses.append(status)
                if not status.connected:
                    errors.append(
                        CollectionError(
                            exchange=adapter.name,
                            symbol="*",
                            data_type="connectivity",
                            code="EXCHANGE_DOWNTIME",
                            message=status.message or f"{adapter.name} is unreachable.",
                        )
                    )
                    self._logger.warning(
                        "Exchange unreachable; skipping symbol fetches",
                        extra={
                            "event": "exchange_unreachable",
                            "exchange": adapter.name,
                            "reason": status.message,
                        },
                    )
                    continue

            symbols_to_fetch = self._symbols
            should_check_markets = (
                self._filter_by_exchange_markets
                or self._discover_markets
                or self._require_spot_verification
            )
            if should_check_markets:
                load_needed = self._discover_markets or self._require_spot_verification
                supported = adapter.get_supported_symbols(load_if_needed=load_needed)
                if supported is None:
                    if self._require_spot_verification:
                        errors.append(
                            CollectionError(
                                exchange=adapter.name,
                                symbol="*",
                                data_type="connectivity",
                                code="VALIDATION_FAILED",
                                message=(
                                    f"Spot market metadata could not be verified for "
                                    f"'{adapter.name}'; skipping collection."
                                ),
                            )
                        )
                        self._logger.warning(
                            "Spot market verification failed; skipping exchange",
                            extra={
                                "event": "spot_verification_failed",
                                "exchange": adapter.name,
                            },
                        )
                        continue
                else:
                    verified_spot_markets[adapter.name] = supported
                    supported_set = set(supported)
                    filtered = tuple(sym for sym in self._symbols if sym in supported_set)
                    skipped = tuple(sym for sym in self._symbols if sym not in supported_set)
                    if skipped:
                        self._logger.info(
                            "Skipped unsupported symbols for exchange",
                            extra={
                                "event": "symbols_skipped_unsupported",
                                "exchange": adapter.name,
                                "skipped": list(skipped),
                            },
                        )
                    symbols_to_fetch = filtered

            for symbol in symbols_to_fetch:
                ticker, ticker_err = self.collect_ticker(adapter, symbol, now=now)
                if ticker is not None:
                    tickers.append(ticker)
                if ticker_err is not None:
                    errors.append(ticker_err)

                book, book_err = self.collect_order_book(adapter, symbol, now=now)
                if book is not None:
                    order_books.append(book)
                if book_err is not None:
                    errors.append(book_err)

        snapshot = CollectionSnapshot(
            collected_at=collected_at,
            exchanges=self.exchange_names,
            symbols=self._symbols,
            exchange_statuses=tuple(statuses),
            tickers=tuple(tickers),
            order_books=tuple(order_books),
            errors=tuple(errors),
            verified_spot_markets=verified_spot_markets if verified_spot_markets else None,
        )
        self._logger.info(
            "Collection cycle complete",
            extra={
                "event": "collection_complete",
                "exchanges": list(snapshot.exchanges),
                "symbols": list(snapshot.symbols),
                "tickers_valid": len(snapshot.tickers),
                "order_books_valid": len(snapshot.order_books),
                "errors_count": len(snapshot.errors),
            },
        )
        return snapshot

    def close(self) -> None:
        """Close all underlying exchange adapters."""
        for adapter in self._adapters:
            adapter.close()
