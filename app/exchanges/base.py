"""Common public market-data exchange adapter interface using CCXT.

Security guarantees:
- Public market-data access ONLY.
- No API keys, secrets, or wallet credentials are requested or accepted.
- No order placement, cancellation, or withdrawal functionality exists.
- CCXT client-side rate limiting is always enforced.

Regional connectivity note:
Adapters are prepared for Binance and Kraken, but neither exchange is assumed
to be accessible from India. Connectivity must be verified independently.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from app.data.models import ExchangeStatus, MarketTicker, OrderBookSnapshot


class ExchangeConnectionError(RuntimeError):
    """Raised when public market-data retrieval fails due to connectivity/API errors."""


class ExchangeTimeoutError(ExchangeConnectionError):
    """Raised when a public exchange request times out."""


class ExchangeRateLimitError(ExchangeConnectionError):
    """Raised when an exchange rate-limit or DDoS protection response is hit."""


class ExchangeUnavailableError(ExchangeConnectionError):
    """Raised when an exchange is temporarily down, in maintenance, or unreachable."""


class UnsupportedSymbolError(ExchangeConnectionError):
    """Raised when a requested trading symbol is not supported by the exchange."""


def _classify_exchange_error(exc: Exception, exchange_name: str, action: str) -> ExchangeConnectionError:
    """Map CCXT or network exceptions to typed ExchangeConnectionError subclasses.

    Inspects exception class names and messages so classification works cleanly
    both when CCXT is installed and when mocked exceptions are used in tests.
    """
    if isinstance(exc, ExchangeConnectionError):
        return exc

    cls_name = type(exc).__name__.lower()
    msg = str(exc).lower()
    detail = f"Failed to {action} from {exchange_name}: {exc}"

    if "ratelimit" in cls_name or "ddosprotection" in cls_name or "429" in msg or "rate limit" in msg:
        return ExchangeRateLimitError(detail)
    if "badsymbol" in cls_name or "does not have market symbol" in msg or "unsupported symbol" in msg:
        return UnsupportedSymbolError(detail)
    if "timeout" in cls_name or isinstance(exc, TimeoutError) or "timed out" in msg:
        return ExchangeTimeoutError(detail)
    if (
        "exchangenotavailable" in cls_name
        or "onmaintenance" in cls_name
        or "unavailable" in msg
        or "maintenance" in msg
        or "503" in msg
    ):
        return ExchangeUnavailableError(detail)
    return ExchangeConnectionError(detail)


_FORBIDDEN_OPTION_KEYS = frozenset(
    {"apiKey", "apikey", "secret", "password", "uid", "privateKey", "walletAddress"}
)


class ExchangeAdapter(ABC):
    """Abstract interface for read-only public cryptocurrency exchange feeds."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical lowercase exchange identifier (e.g., 'binance')."""

    @abstractmethod
    def fetch_ticker(self, symbol: str) -> MarketTicker:
        """Fetch a validated public MarketTicker for the given symbol."""

    @abstractmethod
    def fetch_order_book(self, symbol: str, limit: int = 20) -> OrderBookSnapshot:
        """Fetch a validated public OrderBookSnapshot for the given symbol."""

    @abstractmethod
    def check_connectivity(self) -> ExchangeStatus:
        """Verify public API reachability without raising on network failure."""

    @abstractmethod
    def close(self) -> None:
        """Release any underlying client resources."""

    def get_supported_symbols(self, *, load_if_needed: bool = False) -> tuple[str, ...] | None:
        """Return known supported spot symbols for this exchange, or None if unavailable.

        Implementations should avoid making extra API requests unless
        ``load_if_needed=True`` is explicitly requested.
        """
        return None


class CCXTPublicExchangeAdapter(ExchangeAdapter):
    """Base CCXT adapter restricted strictly to public market data."""

    exchange_id: str = ""
    default_timeout_ms: int = 10_000

    def __init__(
        self,
        *,
        client: Any | None = None,
        timeout_ms: int | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> None:
        if not self.exchange_id:
            raise ValueError("Subclasses must define a non-empty 'exchange_id'.")

        if extra_options:
            forbidden = sorted(set(extra_options.keys()) & _FORBIDDEN_OPTION_KEYS)
            if forbidden:
                raise ValueError(
                    f"Credentials are forbidden in public market-data adapters: {forbidden}"
                )

        self._timeout_ms = timeout_ms if timeout_ms is not None else self.default_timeout_ms
        self._extra_options = dict(extra_options) if extra_options else {}
        self._client = client if client is not None else self._build_ccxt_client()
        self._ensure_rate_limit_enabled()

    @property
    def name(self) -> str:
        return self.exchange_id.lower()

    @property
    def client(self) -> Any:
        """Expose underlying CCXT client for inspection/testing."""
        return self._client

    def _build_ccxt_client(self) -> Any:
        """Instantiate a public-only CCXT exchange client with rate limiting."""
        try:
            import ccxt  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ExchangeConnectionError(
                "CCXT is not installed. Install dependencies with 'pip install -r requirements.txt'."
            ) from exc

        exchange_cls = getattr(ccxt, self.exchange_id, None)
        if exchange_cls is None:
            raise ValueError(f"CCXT does not provide an exchange class named '{self.exchange_id}'.")

        config: dict[str, Any] = {
            "enableRateLimit": True,
            "timeout": self._timeout_ms,
            **self._extra_options,
        }
        # Guarantee rate limiting cannot be overridden to False.
        config["enableRateLimit"] = True
        return exchange_cls(config)

    def _ensure_rate_limit_enabled(self) -> None:
        """Enforce enableRateLimit=True even on injected/mocked clients."""
        if hasattr(self._client, "enableRateLimit"):
            self._client.enableRateLimit = True

    def fetch_ticker(self, symbol: str) -> MarketTicker:
        """Fetch and validate a public ticker from CCXT."""
        try:
            raw = self._client.fetch_ticker(symbol)
        except Exception as exc:
            raise _classify_exchange_error(
                exc, self.name, f"fetch ticker for {symbol}"
            ) from exc

        if not isinstance(raw, dict):
            raise ExchangeConnectionError(
                f"Malformed ticker response from {self.name} for {symbol}: expected dict."
            )

        ts = raw.get("timestamp")
        if ts is None:
            ts = datetime.now(timezone.utc)

        volume = raw.get("baseVolume")
        if volume is None:
            volume = raw.get("quoteVolume")

        return MarketTicker(
            exchange=self.name,
            symbol=raw.get("symbol") or symbol,
            bid=raw.get("bid"),
            ask=raw.get("ask"),
            last=raw.get("last"),
            volume=volume,
            timestamp=ts,
        )

    def fetch_order_book(self, symbol: str, limit: int = 20) -> OrderBookSnapshot:
        """Fetch and validate a public order book snapshot from CCXT."""
        if limit <= 0:
            raise ValueError("Order book limit must be a positive integer.")

        try:
            raw = self._client.fetch_order_book(symbol, limit=limit)
        except Exception as exc:
            raise _classify_exchange_error(
                exc, self.name, f"fetch order book for {symbol}"
            ) from exc

        if not isinstance(raw, dict):
            raise ExchangeConnectionError(
                f"Malformed order book response from {self.name} for {symbol}: expected dict."
            )

        ts = raw.get("timestamp")
        if ts is None:
            ts = datetime.now(timezone.utc)

        return OrderBookSnapshot(
            exchange=self.name,
            symbol=symbol,
            bids=raw.get("bids", []),
            asks=raw.get("asks", []),
            timestamp=ts,
        )

    def check_connectivity(self) -> ExchangeStatus:
        """Check public endpoint reachability and return an ExchangeStatus.

        Never raises on network, timeout, or exchange availability errors.
        """
        start = time.perf_counter()
        rate_limit_active = bool(getattr(self._client, "enableRateLimit", True))
        try:
            self._client.fetch_time()
            latency = Decimal(str(round((time.perf_counter() - start) * 1000, 2)))
            return ExchangeStatus(
                exchange=self.name,
                connected=True,
                rate_limit_enabled=rate_limit_active,
                latency_ms=latency,
                message="Public API reachable.",
            )
        except Exception as exc:
            latency = Decimal(str(round((time.perf_counter() - start) * 1000, 2)))
            return ExchangeStatus(
                exchange=self.name,
                connected=False,
                rate_limit_enabled=rate_limit_active,
                latency_ms=latency,
                message=f"Public API unreachable: {exc}",
            )

    def close(self) -> None:
        """Close underlying client session if supported."""
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                # Never crash on cleanup failure.
                pass

    def get_supported_symbols(self, *, load_if_needed: bool = False) -> tuple[str, ...] | None:
        """Return cached spot market symbols, optionally calling load_markets() once.

        Avoids extra network calls when ``load_if_needed=False`` and no markets
        are cached on the underlying CCXT client.
        """
        markets = getattr(self._client, "markets", None)
        if not isinstance(markets, dict) or not markets:
            if not load_if_needed:
                return None
            load_fn = getattr(self._client, "load_markets", None)
            if not callable(load_fn):
                return None
            try:
                loaded = load_fn()
            except Exception:
                return None
            markets = loaded if isinstance(loaded, dict) else getattr(self._client, "markets", None)
            if not isinstance(markets, dict) or not markets:
                return None

        spot_symbols: list[str] = []
        for sym, meta in markets.items():
            if not isinstance(sym, str) or "/" not in sym or ":" in sym:
                continue
            # Require positive, unambiguous spot market metadata.
            if not isinstance(meta, dict):
                continue
            if meta.get("active") is False:
                continue
            if any(
                meta.get(flag) is True
                for flag in ("swap", "future", "option", "contract", "linear", "inverse")
            ):
                continue
            market_type = meta.get("type")
            spot_flag = meta.get("spot")
            if market_type is not None and str(market_type).lower() != "spot":
                continue
            if spot_flag is False:
                continue
            is_explicit_spot = (spot_flag is True) or (
                market_type is not None and str(market_type).lower() == "spot"
            )
            if not is_explicit_spot:
                continue
            spot_symbols.append(sym.strip().upper())

        return tuple(sorted(set(spot_symbols))) if spot_symbols else None


class BinanceAdapter(CCXTPublicExchangeAdapter):
    """Public market-data adapter for Binance.

    Note: Accessibility from India must be verified independently before use.
    """

    exchange_id = "binance"


class KrakenAdapter(CCXTPublicExchangeAdapter):
    """Public market-data adapter for Kraken.

    Note: Accessibility from India must be verified independently before use.
    """

    exchange_id = "kraken"
