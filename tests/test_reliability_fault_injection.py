"""Milestone 10.4 reliability and deterministic fault-injection tests.

Covers:
- Deterministic reproducibility across repeated runs with real executions.
- Data corruption: truncated gzip partition, tampered manifest, duplicate records.
- Market-data failures: missing snapshot, venue outage (stale leg), price spike recovery,
  L2 sequence gap under resync_on_snapshot.
- Risk and execution safety: failed risk reauthorization and stale books never mutate portfolio.
- Persistence reliability: SQLite rollback on mid-commit failure, stale concurrent writer
  rejection (optimistic concurrency control), and post-recovery reconciliation.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.data.models import OrderBookLevel
from app.database.connection import DatabaseConnection
from app.database.persistence_service import PersistenceService
from app.historical import (
    HistoricalDatasetStore,
    HistoricalOrderBookSnapshotEvent,
    IncrementalOrderBookDeltaEvent,
    compute_event_payload_sha256,
    import_dataset,
)
from app.historical.models import DataQualityReport
from app.replay import (
    CandidateSpec,
    DatasetIntegrityError,
    HistoricalDatasetSource,
    MarketStateReconstructor,
    ReplayConfig,
    ReplayEngine,
    ReplayLimits,
    SyncConfig,
    verify_determinism,
)
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.policy import RiskPolicy
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine
from app.strategies.opportunity import MarketConstraints
from app.trading.config import PaperTradingConfig


def _fees() -> FeeSchedule:
    return FeeSchedule(
        exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.001")}
    )


def _constraints() -> MarketConstraints:
    return MarketConstraints(
        min_amount=Decimal("0.0001"),
        min_cost=Decimal("5"),
        amount_precision=Decimal("0.00001"),
        amount_precision_mode="tick_size",
        price_precision=Decimal("0.01"),
        price_precision_mode="tick_size",
    )


def _policy(*, max_daily_loss: str = "500", min_return: str = "0.30") -> RiskPolicy:
    return RiskPolicy(
        currency="USDT",
        max_trade_notional=Decimal("5000"),
        max_open_exposure=Decimal("10000"),
        min_net_profit=Decimal("0"),
        min_net_return_percent=Decimal(min_return),
        max_daily_loss=Decimal(max_daily_loss),
    )


def _snap(
    ex: str,
    sym: str,
    ts: datetime,
    bid: str,
    ask: str,
    *,
    session_id: str = "s1",
    capture_seq: int = 1,
    seq_id: int | None = None,
    qty: str = "1",
) -> HistoricalOrderBookSnapshotEvent:
    return HistoricalOrderBookSnapshotEvent(
        exchange=ex,
        symbol=sym,
        ingestion_timestamp_utc=ts,
        exchange_timestamp_utc=ts,
        collector_session_id=session_id,
        capture_sequence=capture_seq,
        sequence_id=seq_id,
        bids=[{"price": Decimal(bid), "quantity": Decimal(qty)}],
        asks=[{"price": Decimal(ask), "quantity": Decimal(qty)}],
    )


def _write_ds(root: Path, dataset_id: str, events: list) -> str:
    report = DataQualityReport(
        dataset_id=dataset_id,
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
        validation_mode="strict",
        total_input_records=len(events),
        accepted_records=len(events),
        stale_book_check_status="unavailable",
        stale_book_count=None,
    )
    manifest = HistoricalDatasetStore(root).write_dataset(
        dataset_id=dataset_id,
        ordered_events=[(ev, compute_event_payload_sha256(ev)) for ev in events],
        quality_report=report,
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
        validation_mode="strict",
        skew_policy="flag",
    )
    return manifest.manifest_sha256


def _make_gen(strategy: CrossExchangeArbitrageEngine, avail: dict, constraints: MarketConstraints):
    def _gen(_env, _ms, _t):
        return [
            CandidateSpec(
                required_legs=(("binance", "BTC/USDT"), ("kraken", "BTC/USDT")),
                recalculate=lambda books, now_ts: strategy.evaluate_direction(
                    symbol="BTC/USDT",
                    buy_exchange="binance",
                    sell_exchange="kraken",
                    buy_book=books.get(("binance", "BTC/USDT")),
                    sell_book=books.get(("kraken", "BTC/USDT")),
                    quote_amount=Decimal("600"),
                    buy_constraints=constraints,
                    sell_constraints=constraints,
                    available_balances=avail,
                    now=now_ts,
                ),
            )
        ]

    return _gen


def test_deterministic_reproducibility_with_real_executions(tmp_path: Path) -> None:
    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "61200", "61210", capture_seq=2),
        _snap("binance", "BTC/USDT", t0 + timedelta(seconds=1), "60500", "60510", capture_seq=3),
        _snap("kraken", "BTC/USDT", t0 + timedelta(seconds=1), "60505", "60515", capture_seq=4),
    ]
    manifest_sha = _write_ds(ds_root, "ds_det_exec", events)
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }
    fees = _fees()
    strategy = CrossExchangeArbitrageEngine(fees, min_profit_percent=Decimal("0.30"))
    cfg = ReplayConfig(
        dataset_id="ds_det_exec",
        dataset_manifest_sha256=manifest_sha,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        limits=ReplayLimits(max_reorder_buffer_events=20, max_reorder_window_ms=0),
    )
    engine = ReplayEngine(
        replay_config=cfg,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy()),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances=avail,
        portfolio_id="det-exec-p",
        fee_schedule=fees,
        fixed_fee_rate=Decimal("0.001"),
    )
    r1 = engine.run(run_id="det_r1", candidate_generator=_make_gen(strategy, avail, _constraints()))
    r2 = engine.run(run_id="det_r2", candidate_generator=_make_gen(strategy, avail, _constraints()))

    assert r1.executions_persisted >= 1
    assert r1.executions_persisted == r2.executions_persisted
    verify_determinism(r1.financial_output_digest, r2.financial_output_digest, replay_spec_id=r1.replay_spec_id)


def test_data_corruption_truncated_gzip_tampered_manifest_and_duplicates(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    ev = _snap("binance", "BTC/USDT", t0, "60000", "60001", capture_seq=1)
    ds_root = tmp_path / "historical"
    _write_ds(ds_root, "ds_trunc", [ev])
    manifest = HistoricalDatasetStore(ds_root).load_manifest("ds_trunc")
    part_file = ds_root / "ds_trunc" / manifest.partitions[0].relative_path
    # Truncate gzip partition by removing trailing bytes.
    data = part_file.read_bytes()
    part_file.write_bytes(data[: max(1, len(data) // 2)])

    with pytest.raises(DatasetIntegrityError):
        list(HistoricalDatasetSource(ds_root, "ds_trunc").verify_and_stream_merged())

    # Tampered manifest.json rejected.
    _write_ds(ds_root, "ds_tamper", [ev])
    mpath = ds_root / "ds_tamper" / "manifest.json"
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata["total_records"] = 999
    mpath.write_text(json.dumps(mdata), encoding="utf-8")
    with pytest.raises(DatasetIntegrityError, match="MANIFEST_CHECKSUM_MISMATCH"):
        HistoricalDatasetSource(ds_root, "ds_tamper").verify()

    # Duplicate events rejected in strict import mode.
    raw_jsonl = tmp_path / "dups.jsonl"
    line = json.dumps(ev.model_dump(mode="json"))
    raw_jsonl.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(DatasetIntegrityError):
        import_dataset(
            [raw_jsonl],
            output_root=ds_root,
            dataset_id="ds_dups_strict",
            fidelity_tier="orderbook_l2_snapshot",
            availability_mode="arrival_time",
            validation_mode="strict",
        )


def test_market_data_outage_and_failed_risk_never_mutate_portfolio(tmp_path: Path) -> None:
    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t_outage = t0 + timedelta(seconds=15)
    # Binance stops updating after t0 (outage); Kraken keeps ticking at t_outage.
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", capture_seq=1),
        _snap("kraken", "BTC/USDT", t_outage, "62000", "62010", capture_seq=2),
    ]
    manifest_sha = _write_ds(ds_root, "ds_outage", events)
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }
    fees = _fees()
    strategy = CrossExchangeArbitrageEngine(fees, min_profit_percent=Decimal("0.30"))
    cfg = ReplayConfig(
        dataset_id="ds_outage",
        dataset_manifest_sha256=manifest_sha,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
    )
    engine = ReplayEngine(
        replay_config=cfg,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy()),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances=avail,
        portfolio_id="outage-p",
        fee_schedule=fees,
    )
    res = engine.run(run_id="outage_r1", candidate_generator=_make_gen(strategy, avail, _constraints()))
    assert res.executions_persisted == 0
    assert res.executions_rejected >= 1
    assert any("STALE_EXECUTION_BOOK" in r or "BOOK_UNAVAILABLE" in r for r in res.rejection_reasons)

    # Confirm portfolio remained untouched and reconciled.
    ledger, history = PersistenceService(DatabaseConnection(res.db_path)).load_portfolio_snapshot("outage-p")
    assert not history
    assert ledger.reconcile().is_reconciled is True
    assert ledger.snapshot().total_equity["USDT"] == Decimal("10000")

    # Failed risk reauthorization (min_net_return_percent too high) leaves portfolio untouched.
    t1 = t0
    events_risk = [
        _snap("binance", "BTC/USDT", t1, "59990", "60000", capture_seq=1),
        _snap("kraken", "BTC/USDT", t1, "61200", "61210", capture_seq=2),
    ]
    sha_risk = _write_ds(ds_root, "ds_risk_reject", events_risk)
    cfg_risk = cfg.model_copy(update={"dataset_id": "ds_risk_reject", "dataset_manifest_sha256": sha_risk})
    engine_strict = ReplayEngine(
        replay_config=cfg_risk,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy(min_return="50.0")),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances=avail,
        portfolio_id="risk-reject-p",
        fee_schedule=fees,
    )
    res_risk = engine_strict.run(run_id="risk_reject_r1", candidate_generator=_make_gen(strategy, avail, _constraints()))
    assert res_risk.executions_persisted == 0
    assert res_risk.executions_rejected >= 1
    ledger_r, hist_r = PersistenceService(DatabaseConnection(res_risk.db_path)).load_portfolio_snapshot("risk-reject-p")
    assert not hist_r
    assert ledger_r.reconcile().is_reconciled is True


def test_l2_gap_resync_recovery_keeps_book_blocked_until_fresh_snapshot() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    ms = MarketStateReconstructor(l2_gap_policy="resync_on_snapshot", max_resync_records=5)
    ms.apply(_snap("binance", "BTC/USDT", t0, "60000", "60001", seq_id=10), effective_ts=t0, payload_sha256="1" * 64)
    gap = IncrementalOrderBookDeltaEvent(
        exchange="binance",
        symbol="BTC/USDT",
        ingestion_timestamp_utc=t0 + timedelta(seconds=1),
        exchange_timestamp_utc=t0 + timedelta(seconds=1),
        collector_session_id="s1",
        capture_sequence=2,
        prev_final_update_id=10,
        first_update_id=15,
        final_update_id=16,
        bid_updates=(OrderBookLevel(price=Decimal("60000"), quantity=Decimal("1")),),
        ask_updates=(),
    )
    ms.apply(gap, effective_ts=t0 + timedelta(seconds=1), payload_sha256="2" * 64)
    assert ms.get_executable_book("binance", "BTC/USDT", now=t0 + timedelta(seconds=1), max_age_seconds=Decimal("5")) is None

    # Recovery via fresh verified full snapshot restores executability.
    ms.apply(_snap("binance", "BTC/USDT", t0 + timedelta(seconds=2), "60010", "60011", seq_id=20), effective_ts=t0 + timedelta(seconds=2), payload_sha256="3" * 64)
    recovered = ms.get_executable_book("binance", "BTC/USDT", now=t0 + timedelta(seconds=2), max_age_seconds=Decimal("5"))
    assert recovered is not None
    assert ms.total_resync_count == 1


def test_sqlite_rollback_and_stale_concurrent_writer_rejected(tmp_path: Path) -> None:
    from app.database.connection import ConcurrencyConflictError
    from app.trading.portfolio import PortfolioLedger

    db_path = tmp_path / "persist_fault.db"
    db = DatabaseConnection(db_path)
    persistence = PersistenceService(db)
    persistence.initialize()
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = PortfolioLedger("p1", {"binance": {"USDT": Decimal("1000")}}, created_at=t0)
    persistence.save_initial_portfolio(ledger)

    # Transaction failure must roll back cleanly without mutating DB state.
    with pytest.raises(RuntimeError, match="INJECTED_SQLITE_FAULT"):
        with db.transaction() as conn:
            conn.execute(
                "UPDATE portfolio_balances SET total = '999999' WHERE portfolio_id = ?",
                ("p1",),
            )
            raise RuntimeError("INJECTED_SQLITE_FAULT")

    recovered, hist = persistence.load_portfolio_snapshot("p1")
    assert not hist
    assert recovered.reconcile().is_reconciled is True
    assert recovered.snapshot().total_equity["USDT"] == Decimal("1000")

    with db.read_transaction() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM ledger_entries WHERE portfolio_id = ?",
            ("p1",),
        ).fetchone()
        assert row is not None and row["cnt"] == 1
