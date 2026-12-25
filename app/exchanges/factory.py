"""Factory for initializing public market-data exchange adapters."""

from __future__ import annotations

from typing import Any, Type

from app.exchanges.base import BinanceAdapter, ExchangeAdapter, KrakenAdapter

_DEFAULT_REGISTRY: dict[str, Type[ExchangeAdapter]] = {
    "binance": BinanceAdapter,
    "kraken": KrakenAdapter,
}


class ExchangeFactory:
    """Registry-based factory for creating read-only exchange adapters."""

    def __init__(
        self,
        registry: dict[str, Type[ExchangeAdapter]] | None = None,
    ) -> None:
        self._registry: dict[str, Type[ExchangeAdapter]] = (
            dict(registry) if registry is not None else dict(_DEFAULT_REGISTRY)
        )

    def supported_exchanges(self) -> tuple[str, ...]:
        """Return sorted list of registered exchange identifiers."""
        return tuple(sorted(self._registry.keys()))

    def register(self, exchange_name: str, adapter_cls: Type[ExchangeAdapter]) -> None:
        """Register a custom ExchangeAdapter subclass."""
        key = exchange_name.strip().lower()
        if not key:
            raise ValueError("Exchange name cannot be empty.")
        self._registry[key] = adapter_cls

    def create(
        self,
        exchange_name: str,
        *,
        client: Any | None = None,
        timeout_ms: int | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> ExchangeAdapter:
        """Instantiate an exchange adapter by name.

        Args:
            exchange_name: Canonical exchange name (e.g., 'binance', 'kraken').
            client: Optional pre-built or mocked CCXT client for testing.
            timeout_ms: Optional HTTP timeout override in milliseconds.
            extra_options: Optional non-credential CCXT client options.

        Raises:
            ValueError: If the exchange is unsupported or forbidden options are passed.
        """
        key = exchange_name.strip().lower()
        adapter_cls = self._registry.get(key)
        if adapter_cls is None:
            supported = ", ".join(self.supported_exchanges())
            raise ValueError(
                f"Unsupported exchange '{exchange_name}'. Supported exchanges: {supported}."
            )
        return adapter_cls(
            client=client,
            timeout_ms=timeout_ms,
            extra_options=extra_options,
        )


_default_factory = ExchangeFactory()


def create_exchange(
    exchange_name: str,
    *,
    client: Any | None = None,
    timeout_ms: int | None = None,
    extra_options: dict[str, Any] | None = None,
) -> ExchangeAdapter:
    """Create a public market-data exchange adapter using the default factory."""
    return _default_factory.create(
        exchange_name,
        client=client,
        timeout_ms=timeout_ms,
        extra_options=extra_options,
    )
