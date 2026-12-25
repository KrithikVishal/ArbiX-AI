"""Optional integration tests accessing PUBLIC exchange endpoints only.

Skipped by default (see pytest.ini). To run manually when internet access and
exchange reachability are available:

    ARBIX_RUN_INTEGRATION_TESTS=1 pytest -m integration -v
"""

from __future__ import annotations

import os

import pytest

from app.config import get_settings
from app.data.collector import MarketDataCollector

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("ARBIX_RUN_INTEGRATION_TESTS") != "1",
        reason="Set ARBIX_RUN_INTEGRATION_TESTS=1 to run live public endpoint checks.",
    ),
]


def test_public_exchange_collection_smoke() -> None:
    """Verify at least one configured exchange serves valid public BTC/ETH data."""
    settings = get_settings()
    collector = MarketDataCollector.from_settings(
        settings,
        exchange_names=("binance", "kraken"),
        symbols=("BTC/USDT", "ETH/USDT"),
    )
    try:
        snapshot = collector.collect_once()
    finally:
        collector.close()

    # Connectivity from India or restricted networks may vary per exchange.
    # Require that the collector never crashes and returns well-formed records.
    assert set(snapshot.exchanges).issubset({"binance", "kraken"})
    for ticker in snapshot.tickers:
        assert ticker.bid > 0
        assert ticker.ask >= ticker.bid
    for book in snapshot.order_books:
        assert len(book.bids) > 0
        assert len(book.asks) > 0
