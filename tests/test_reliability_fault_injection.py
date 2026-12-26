"""Milestone 10.4 reliability and deterministic fault-injection tests.

Covers:
- Deterministic reproducibility across repeated runs with real executions.
- Data corruption: truncated gzip partition, tampered manifest, duplicate records.
- Market-data failures: missing venue snapshot, venue outage (stale leg),
  unsynchronized cross-exchange venue skew, price spike and recovery, L2 sequence
  gap under resync_on_snapshot.
- Risk and execution safety: failed risk reauthorization and invalid/stale books
  never mutate the portfolio.
- Persistence reliability: SQLite rollback on mid-commit failure, real optimistic
  concurrency rejection across two independent sessions, and atomic os.replace
  crash recovery boundary.
"""

from __future__ import annotations

import json
import os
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


def test_sqlite_transaction_rollback_preserves_state(tmp_path: Path) -> None:
    from app.trading.portfolio import PortfolioLedger

    db_path = tmp_path / "persist_rollback.db"
    db = DatabaseConnection(db_path)
    persistence = PersistenceService(db)
    persistence.initialize()
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = PortfolioLedger("p1", {"binance": {"USDT": Decimal("1000")}}, created_at=t0)
    persistence.save_initial_portfolio(ledger)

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


def test_real_optimistic_concurrency_conflict_across_independent_sessions(tmp_path: Path) -> None:
    from app.data.models import OrderBookSnapshot
    from app.database.connection import ConcurrencyConflictError
    from app.risk.integration import evaluate_opportunity
    from app.risk.models import RiskContext
    from app.trading.engine import PaperExecutionRequest
    from app.trading.session import PersistentPaperTradingSession

    db_path = tmp_path / "concurrent.db"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }
    fees = _fees()
    paper_cfg = PaperTradingConfig(
        enabled=True,
        starting_balance=Decimal("10000"),
        max_order_book_age_seconds=10,
    )

    p_init = PersistenceService(DatabaseConnection(db_path))
    PersistentPaperTradingSession.start_new(
        config=paper_cfg,
        persistence=p_init,
        portfolio_id="conc-p",
        initial_balances=avail,
        created_at=t0,
        fee_schedule=fees,
        fixed_fee_rate=Decimal("0.001"),
    )

    # Recover the exact same portfolio state through two independent session instances.
    p1 = PersistenceService(DatabaseConnection(db_path))
    p2 = PersistenceService(DatabaseConnection(db_path))
    s1 = PersistentPaperTradingSession.recover(
        config=paper_cfg,
        persistence=p1,
        portfolio_id="conc-p",
        fee_schedule=fees,
        fixed_fee_rate=Decimal("0.001"),
    )
    s2 = PersistentPaperTradingSession.recover(
        config=paper_cfg,
        persistence=p2,
        portfolio_id="conc-p",
        fee_schedule=fees,
        fixed_fee_rate=Decimal("0.001"),
    )

    buy_book = OrderBookSnapshot(
        exchange="binance",
        symbol="BTC/USDT",
        bids=(OrderBookLevel(price=Decimal("59990"), quantity=Decimal("1")),),
        asks=(OrderBookLevel(price=Decimal("60000"), quantity=Decimal("1")),),
        timestamp=t0,
    )
    sell_book = OrderBookSnapshot(
        exchange="kraken",
        symbol="BTC/USDT",
        bids=(OrderBookLevel(price=Decimal("61200"), quantity=Decimal("1")),),
        asks=(OrderBookLevel(price=Decimal("61210"), quantity=Decimal("1")),),
        timestamp=t0,
    )
    strategy = CrossExchangeArbitrageEngine(fees, min_profit_percent=Decimal("0.30"))
    constraints = _constraints()
    opp = strategy.evaluate_direction(
        symbol="BTC/USDT",
        buy_exchange="binance",
        sell_exchange="kraken",
        buy_book=buy_book,
        sell_book=sell_book,
        quote_amount=Decimal("600"),
        buy_constraints=constraints,
        sell_constraints=constraints,
        available_balances=avail,
        now=t0,
    )
    evaluated = evaluate_opportunity(
        opp,
        RiskEngine(_policy()),
        RiskContext(currency="USDT", daily_pnl=Decimal("0"), open_exposure=Decimal("0")),
        now=t0,
    )
    assert evaluated.risk_assessment.approved is True

    req1 = PaperExecutionRequest(opportunity_id="conc-opp-1", risk_decision=evaluated, requested_at=t0)
    req2 = PaperExecutionRequest(opportunity_id="conc-opp-2", risk_decision=evaluated, requested_at=t0)

    # First session commits a valid execution.
    res1 = s1.execute_approved(
        req1,
        order_books={("binance", "BTC/USDT"): buy_book, ("kraken", "BTC/USDT"): sell_book},
        execution_id="conc-exec-1",
        executed_at=t0,
    )
    assert res1.lifecycle_stage == "persisted"

    # Second (stale) session must be rejected by real optimistic concurrency control.
    with pytest.raises(ConcurrencyConflictError):
        s2.execute_approved(
            req2,
            order_books={("binance", "BTC/USDT"): buy_book, ("kraken", "BTC/USDT"): sell_book},
            execution_id="conc-exec-2",
            executed_at=t0,
        )

    # Persisted state retains only session 1's execution and reconciles cleanly.
    final_ledger, final_hist = PersistenceService(DatabaseConnection(db_path)).load_portfolio_snapshot("conc-p")
    assert len(final_hist) == 1
    assert final_hist[0].execution_id == "conc-exec-1"
    assert final_ledger.reconcile().is_reconciled is True


def test_os_replace_failure_during_checkpoint_leaves_db_ahead_and_cleans_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.replay.checkpoint import CheckpointIntegrityError

    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "61200", "61210", capture_seq=2),
        _snap("binance", "BTC/USDT", t0 + timedelta(seconds=1), "60500", "60510", capture_seq=3),
    ]
    manifest_sha = _write_ds(ds_root, "ds_os_replace", events)
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }
    fees = _fees()
    strategy = CrossExchangeArbitrageEngine(fees, min_profit_percent=Decimal("0.30"))
    cfg = ReplayConfig(
        dataset_id="ds_os_replace",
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
        portfolio_id="os-replace-p",
        fee_schedule=fees,
        fixed_fee_rate=Decimal("0.001"),
    )

    real_replace = os.replace
    replace_calls = 0

    def _fail_second_replace(src, dst) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError("SIMULATED_OS_REPLACE_FAILURE")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second_replace)
    with pytest.raises(OSError, match="SIMULATED_OS_REPLACE_FAILURE"):
        engine.run(
            run_id="os_replace_run",
            candidate_generator=_make_gen(strategy, avail, _constraints()),
            checkpoint_every_events=1,
        )

    monkeypatch.setattr(os, "replace", real_replace)
    run_dir = replay_root / engine.spec.replay_spec_id / "os_replace_run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_1 = ckpt_dir / "ckpt_00000001.json"
    assert ckpt_1.is_file()
    assert not (ckpt_dir / "ckpt_00000002.json").exists()
    # Temp file cleaned up on failure.
    assert not list(ckpt_dir.glob(".tmp_ckpt_*"))

    # DB has the committed execution from event 2 while ckpt_1 is at event 1.
    ledger, hist = PersistenceService(DatabaseConnection(run_dir / "replay.db")).load_portfolio_snapshot("os-replace-p")
    assert len(hist) >= 1
    assert ledger.reconcile().is_reconciled is True

    with pytest.raises(CheckpointIntegrityError, match="DB_AHEAD_OF_CHECKPOINT_OPERATOR_REQUIRED"):
        engine.resume(
            run_id="os_replace_run",
            checkpoint_path=ckpt_1,
            candidate_generator=_make_gen(strategy, avail, _constraints()),
        )


def test_missing_venue_snapshot_and_venue_skew_block_execution_without_mutation(tmp_path: Path) -> None:
    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }
    fees = _fees()
    strategy = CrossExchangeArbitrageEngine(fees, min_profit_percent=Decimal("0.30"))

    # 1. Missing venue snapshot (only binance present; kraken never initialized).
    sha_miss = _write_ds(ds_root, "ds_miss_venue", [_snap("binance", "BTC/USDT", t0, "59990", "60000", capture_seq=1)])
    cfg_miss = ReplayConfig(
        dataset_id="ds_miss_venue",
        dataset_manifest_sha256=sha_miss,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=500),
    )
    res_miss = ReplayEngine(
        replay_config=cfg_miss,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy()),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances=avail,
        portfolio_id="miss-venue-p",
        fee_schedule=fees,
    ).run(run_id="miss_venue_r1", candidate_generator=_make_gen(strategy, avail, _constraints()))
    assert res_miss.executions_persisted == 0
    assert any("BOOK_UNAVAILABLE:kraken:BTC/USDT:UNINITIALIZED" in r for r in res_miss.rejection_reasons)
    l_miss, h_miss = PersistenceService(DatabaseConnection(res_miss.db_path)).load_portfolio_snapshot("miss-venue-p")
    assert not h_miss
    assert l_miss.reconcile().is_reconciled is True
    assert l_miss.snapshot().total_equity["USDT"] == Decimal("10000")

    # 2. Both books individually fresh (age <= 5s) but skew 2000ms > 500ms limit.
    events_skew = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0 + timedelta(seconds=2), "61200", "61210", capture_seq=2),
    ]
    sha_skew = _write_ds(ds_root, "ds_skew_stress", events_skew)
    cfg_skew = cfg_miss.model_copy(update={"dataset_id": "ds_skew_stress", "dataset_manifest_sha256": sha_skew})
    res_skew = ReplayEngine(
        replay_config=cfg_skew,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy()),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances=avail,
        portfolio_id="skew-stress-p",
        fee_schedule=fees,
    ).run(run_id="skew_stress_r1", candidate_generator=_make_gen(strategy, avail, _constraints()))
    assert res_skew.executions_persisted == 0
    assert any("VENUE_SKEW_EXCEEDED" in r for r in res_skew.rejection_reasons)
    l_skew, h_skew = PersistenceService(DatabaseConnection(res_skew.db_path)).load_portfolio_snapshot("skew-stress-p")
    assert not h_skew
    assert l_skew.reconcile().is_reconciled is True


def test_price_spike_and_recovery_recalculates_cleanly_and_reconciles(tmp_path: Path) -> None:
    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=10)
    t2 = t0 + timedelta(seconds=20)

    # Three distinct phases (normal -> spike -> recovery) separated past max_book_age_seconds:
    # - t0 (normal): tight spread, no arbitrage.
    # - t1 (spike): kraken bid jumps to 61500 vs binance ask 60000 -> exactly 1 execution at t1.
    # - t2 (recovery): kraken updates back to tight 60002 first, then binance to 60010 -> 0 executions.
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "59995", "60005", capture_seq=2),
        _snap("binance", "BTC/USDT", t1, "59990", "60000", capture_seq=3),
        _snap("kraken", "BTC/USDT", t1, "61500", "61510", capture_seq=4),
        _snap("kraken", "BTC/USDT", t2, "60002", "60012", capture_seq=5),
        _snap("binance", "BTC/USDT", t2, "60000", "60010", capture_seq=6),
    ]
    manifest_sha = _write_ds(ds_root, "ds_spike_rec", events)
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }
    fees = _fees()
    strategy = CrossExchangeArbitrageEngine(fees, min_profit_percent=Decimal("0.30"))
    cfg = ReplayConfig(
        dataset_id="ds_spike_rec",
        dataset_manifest_sha256=manifest_sha,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        limits=ReplayLimits(max_reorder_buffer_events=20, max_reorder_window_ms=0),
    )
    res = ReplayEngine(
        replay_config=cfg,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy()),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances=avail,
        portfolio_id="spike-rec-p",
        fee_schedule=fees,
        fixed_fee_rate=Decimal("0.001"),
    ).run(run_id="spike_rec_r1", candidate_generator=_make_gen(strategy, avail, _constraints()))

    assert res.events_processed == 6
    assert res.executions_attempted == 6
    assert res.executions_persisted == 1
    assert res.executions_rejected == 5

    ledger, history = PersistenceService(DatabaseConnection(res.db_path)).load_portfolio_snapshot("spike-rec-p")
    assert len(history) == 1

    # Explicitly verify phase attribution by persisted execution timestamps.
    normal_execs = [ex for ex in history if ex.started_at == t0]
    spike_execs = [ex for ex in history if ex.started_at == t1]
    recovery_execs = [ex for ex in history if ex.started_at == t2]
    assert len(normal_execs) == 0
    assert len(spike_execs) == 1
    assert len(recovery_execs) == 0
    assert spike_execs[0].completed_at == t1
    assert ledger.reconcile().is_reconciled is True
