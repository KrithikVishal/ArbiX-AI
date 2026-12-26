"""Tests for MarketStateReconstructor, ExecutionSynchronizer, and ReplayExecutionAdapter."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.historical import (
    HistoricalOrderBookSnapshotEvent,
    IncrementalOrderBookDeltaEvent,
)
from app.replay import (
    ExecutionSynchronizer,
    LookAheadViolationError,
    MarketStateReconstructor,
    ReconstructionFailureError,
    SyncConfig,
)
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.models import RiskContext
from app.risk.policy import RiskPolicy
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine


def _snap(ex: str, sym: str, ts: datetime, bid: str, ask: str, seq: int | None = 10) -> HistoricalOrderBookSnapshotEvent:
    return HistoricalOrderBookSnapshotEvent(
        exchange=ex,
        symbol=sym,
        ingestion_timestamp_utc=ts,
        exchange_timestamp_utc=ts,
        collector_session_id="s1",
        capture_sequence=1,
        sequence_id=seq,
        bids=[{"price": Decimal(bid), "quantity": Decimal("2")}],
        asks=[{"price": Decimal(ask), "quantity": Decimal("2")}],
    )


def _delta(ex: str, sym: str, ts: datetime, prev_final: int, first: int, final: int) -> IncrementalOrderBookDeltaEvent:
    return IncrementalOrderBookDeltaEvent(
        exchange=ex,
        symbol=sym,
        ingestion_timestamp_utc=ts,
        exchange_timestamp_utc=ts,
        collector_session_id="s1",
        capture_sequence=2,
        prev_final_update_id=prev_final,
        first_update_id=first,
        final_update_id=final,
        bid_updates=(OrderBookLevel(price=Decimal("60000"), quantity=Decimal("3")),),
        ask_updates=(),
    )


def test_l2_gap_fail_on_gap_and_resync_on_snapshot() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=1)
    t2 = t0 + timedelta(seconds=2)

    strict = MarketStateReconstructor(l2_gap_policy="fail_on_gap")
    strict.apply(_snap("binance", "BTC/USDT", t0, "60000", "60001", seq=10), effective_ts=t0, payload_sha256="a" * 64)
    # Contiguous delta [11, 12] succeeds.
    strict.apply(_delta("binance", "BTC/USDT", t1, 10, 11, 12), effective_ts=t1, payload_sha256="b" * 64)
    assert strict.get_state("binance", "BTC/USDT") == "VALID_INCREMENTAL"
    # Gap [14, 15] after 12 raises immediately.
    with pytest.raises(ReconstructionFailureError, match="L2_SEQUENCE_GAP"):
        strict.apply(_delta("binance", "BTC/USDT", t2, 12, 14, 15), effective_ts=t2, payload_sha256="c" * 64)

    resync = MarketStateReconstructor(l2_gap_policy="resync_on_snapshot")
    resync.apply(_snap("binance", "BTC/USDT", t0, "60000", "60001", seq=10), effective_ts=t0, payload_sha256="a" * 64)
    tr = resync.apply(_delta("binance", "BTC/USDT", t1, 10, 12, 13), effective_ts=t1, payload_sha256="b" * 64)
    assert tr.new_state == "INVALID_GAP"
    assert resync.get_executable_book("binance", "BTC/USDT", now=t1, max_age_seconds=Decimal("5")) is None
    # Unsynced delta discarded and counted.
    resync.apply(_delta("binance", "BTC/USDT", t2, 13, 14, 15), effective_ts=t2, payload_sha256="c" * 64)
    assert resync.dropped_unsynced_deltas == 1
    # Fresh full snapshot restores executability.
    resync.apply(_snap("binance", "BTC/USDT", t2, "60005", "60006", seq=20), effective_ts=t2, payload_sha256="d" * 64)
    book = resync.get_executable_book("binance", "BTC/USDT", now=t2, max_age_seconds=Decimal("5"))
    assert book is not None
    assert len(resync.resync_records) == 1


def test_stale_book_and_look_ahead_book_blocked() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    ms = MarketStateReconstructor()
    ms.apply(_snap("binance", "BTC/USDT", t0, "60000", "60001"), effective_ts=t0, payload_sha256="a" * 64)

    with pytest.raises(LookAheadViolationError, match="LOOK_AHEAD_BOOK"):
        ms.get_executable_book("binance", "BTC/USDT", now=t0 - timedelta(seconds=1), max_age_seconds=Decimal("5"))

    assert ms.get_executable_book("binance", "BTC/USDT", now=t0 + timedelta(seconds=10), max_age_seconds=Decimal("2")) is None
    assert ms.get_state("binance", "BTC/USDT") == "STALE"


def test_synchronizer_rejects_venue_skew_and_reauthorizes_risk() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t_skew = t0 + timedelta(seconds=3)

    ms = MarketStateReconstructor()
    ms.apply(_snap("binance", "BTC/USDT", t0, "60000", "60001"), effective_ts=t0, payload_sha256="a" * 64)
    ms.apply(_snap("kraken", "BTC/USDT", t_skew, "61000", "61001"), effective_ts=t_skew, payload_sha256="b" * 64)

    policy = RiskPolicy(
        currency="USDT",
        max_trade_notional=Decimal("5000"),
        max_open_exposure=Decimal("10000"),
        min_net_profit=Decimal("0"),
        min_net_return_percent=Decimal("0.1"),
        max_daily_loss=Decimal("500"),
    )
    risk_engine = RiskEngine(policy)
    strategy = CrossExchangeArbitrageEngine(FeeSchedule(), min_profit_percent=Decimal("0.1"))
    sync = ExecutionSynchronizer(SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=500))

    decision, _ = sync.evaluate_candidate(
        required_legs=(("binance", "BTC/USDT"), ("kraken", "BTC/USDT")),
        market_state=ms,
        recalculate=lambda books, now_ts: strategy.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=books[("binance", "BTC/USDT")],
            sell_book=books[("kraken", "BTC/USDT")],
            quote_amount=Decimal("1000"),
            now=now_ts,
        ),
        risk_engine=risk_engine,
        risk_context=RiskContext(currency="USDT", daily_pnl=Decimal("0"), open_exposure=Decimal("0")),
        clock_now=t_skew,
    )
    assert decision.approved is False
    assert any("VENUE_SKEW_EXCEEDED" in r for r in decision.rejection_reasons)

    # Now with relaxed skew, risk engine still rejects when daily loss limit is already breached.
    sync_ok = ExecutionSynchronizer(SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=5000))
    decision_loss, _ = sync_ok.evaluate_candidate(
        required_legs=(("binance", "BTC/USDT"), ("kraken", "BTC/USDT")),
        market_state=ms,
        recalculate=lambda books, now_ts: strategy.evaluate_direction(
            symbol="BTC/USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            buy_book=books[("binance", "BTC/USDT")],
            sell_book=books[("kraken", "BTC/USDT")],
            quote_amount=Decimal("1000"),
            now=now_ts,
        ),
        risk_engine=risk_engine,
        risk_context=RiskContext(currency="USDT", daily_pnl=Decimal("-600"), open_exposure=Decimal("0")),
        clock_now=t_skew,
    )
    assert decision_loss.approved is False
    assert decision_loss.evaluated_opportunity is not None
    assert decision_loss.evaluated_opportunity.risk_assessment.approved is False
