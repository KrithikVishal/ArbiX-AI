"""Final corrective review regression tests for Milestones 10.2b + 10.3.

Covers:
1. Same-session ordering contract across multiple symbols/exchanges & partition layouts,
   explicit timestamp/sequence contradiction detection inside verify_and_stream_merged().
2. Exchange-specific historical valuation (Binance vs Kraken BTC/USDT divergence) +
   explicit stale and missing valuation price errors.
3. Fee conversion provenance (same fee currency with different prices across venues,
   missing and stale conversion prices).
4. Explicit max_open_partitions resource bound (many partitions for a single symbol).
5. End-to-end crash-recovery boundaries (DB ahead of checkpoint, checkpoint ahead of DB,
   valid resume after committed execution matching uninterrupted replay).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.backtesting import BacktestConfig, BacktestEngine
from app.backtesting.engine import _convert_fill_fee
from app.historical import (
    HistoricalDatasetStore,
    HistoricalOrderBookSnapshotEvent,
    compute_event_payload_sha256,
)
from app.historical.models import DataQualityReport
from app.replay import (
    CheckpointIntegrityError,
    HistoricalDatasetSource,
    OrderingContradictionError,
    ReplayConfig,
    ReplayEngine,
    ReplayLimitExceededError,
    ReplayLimits,
    SyncConfig,
    verify_determinism,
)
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.policy import RiskPolicy
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine
from app.trading.config import PaperTradingConfig
from app.trading.models import PaperFill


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


def _snap(
    ex: str,
    sym: str,
    ts: datetime,
    bid: str,
    ask: str,
    *,
    session_id: str = "s1",
    capture_seq: int = 1,
    qty: str = "1",
) -> HistoricalOrderBookSnapshotEvent:
    return HistoricalOrderBookSnapshotEvent(
        exchange=ex,
        symbol=sym,
        ingestion_timestamp_utc=ts,
        exchange_timestamp_utc=ts,
        collector_session_id=session_id,
        capture_sequence=capture_seq,
        bids=[{"price": Decimal(bid), "quantity": Decimal(qty)}],
        asks=[{"price": Decimal(ask), "quantity": Decimal(qty)}],
    )


def _policy() -> RiskPolicy:
    return RiskPolicy(
        currency="USDT",
        max_trade_notional=Decimal("5000"),
        max_open_exposure=Decimal("10000"),
        min_net_profit=Decimal("0"),
        min_net_return_percent=Decimal("0.30"),
        max_daily_loss=Decimal("500"),
    )


def test_same_session_merge_ordering_and_contradiction_detection(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=1)

    # Same session, same timestamp across distinct symbols & exchanges:
    # capture_sequence=1 (kraken ETH/USDT) MUST precede capture_sequence=2 (binance BTC/USDT).
    valid_events = [
        _snap("binance", "BTC/USDT", t0, "60000", "60001", session_id="s1", capture_seq=2),
        _snap("kraken", "ETH/USDT", t0, "3000", "3001", session_id="s1", capture_seq=1),
    ]
    sha_valid = _write_ds(tmp_path, "ds_same_sess", valid_events)
    src = HistoricalDatasetSource(tmp_path, "ds_same_sess", expected_manifest_sha256=sha_valid)
    merged = list(src.verify_and_stream_merged())
    assert [(e.event.exchange, e.event.symbol, e.event.capture_sequence) for e in merged] == [
        ("kraken", "ETH/USDT", 1),
        ("binance", "BTC/USDT", 2),
    ]

    # Same session, increasing capture_sequence with decreasing timestamp across partitions -> rejected!
    contradict_events = [
        _snap("binance", "BTC/USDT", t1, "60000", "60001", session_id="s1", capture_seq=1),
        _snap("kraken", "ETH/USDT", t0, "3000", "3001", session_id="s1", capture_seq=2),
    ]
    sha_bad = _write_ds(tmp_path, "ds_contradict", contradict_events)
    src_bad = HistoricalDatasetSource(tmp_path, "ds_contradict", expected_manifest_sha256=sha_bad)
    with pytest.raises(OrderingContradictionError, match="TIMESTAMP_SEQUENCE_CONTRADICTION"):
        list(src_bad.verify_and_stream_merged())


def test_merge_partition_layout_determinism_across_sessions(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    ev_a = _snap("binance", "BTC/USDT", t0, "60000", "60001", session_id="sess-alpha", capture_seq=42)
    ev_b = _snap("kraken", "ETH/USDT", t0, "3000", "3001", session_id="sess-beta", capture_seq=3)

    sha1 = _write_ds(tmp_path, "ds_layout_1", [ev_a, ev_b])
    sha2 = _write_ds(tmp_path, "ds_layout_2", [ev_b, ev_a])

    out1 = list(HistoricalDatasetSource(tmp_path, "ds_layout_1", expected_manifest_sha256=sha1).verify_and_stream_merged())
    out2 = list(HistoricalDatasetSource(tmp_path, "ds_layout_2", expected_manifest_sha256=sha2).verify_and_stream_merged())

    assert [e.payload_sha256 for e in out1] == [e.payload_sha256 for e in out2]
    assert [e.event.collector_session_id for e in out1] == ["sess-alpha", "sess-beta"]


def test_venue_specific_historical_valuation_and_stale_price_guard(tmp_path: Path) -> None:
    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=1)
    t_stale = t0 + timedelta(seconds=20)

    # Materially different BTC/USDT prices at the same timestamp on Binance (60000) vs Kraken (62000).
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60010", session_id="s1", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "61990", "62010", session_id="s1", capture_seq=2),
        _snap("binance", "BTC/USDT", t1, "59990", "60010", session_id="s1", capture_seq=3),
        _snap("kraken", "BTC/USDT", t1, "61990", "62010", session_id="s1", capture_seq=4),
    ]
    manifest_sha = _write_ds(ds_root, "ds_venue_val", events)

    cfg = BacktestConfig(
        dataset_id="ds_venue_val",
        dataset_manifest_sha256=manifest_sha,
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        start_utc=t0,
        end_utc=t1,
        initial_balances={
            "binance": {"USDT": Decimal("1000"), "BTC": Decimal("1")},
            "kraken": {"USDT": Decimal("2000"), "BTC": Decimal("1")},
        },
        trade_quote_amount=Decimal("1000"),
        min_profit_percent=Decimal("10.0"),  # prevent trade so we isolate valuation
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        risk_policy=_policy(),
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("3000"), max_order_book_age_seconds=10),
    )
    res = BacktestEngine(dataset_root=ds_root, replay_root=replay_root).run(cfg, run_id="venue_val_01")
    # Independent expected equity: 1000 + 2000 + (1 * 60000 on binance) + (1 * 62000 on kraken) = 125000.
    assert res.metrics.initial_equity == Decimal("125000")
    assert res.metrics.final_equity == Decimal("125000")

    # Stale venue valuation price when Binance updates at t_stale while Kraken remains at t0.
    events_stale = [
        _snap("binance", "BTC/USDT", t0, "59990", "60010", session_id="s1", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "61990", "62010", session_id="s1", capture_seq=2),
        _snap("binance", "BTC/USDT", t_stale, "59990", "60010", session_id="s1", capture_seq=3),
    ]
    sha_stale = _write_ds(ds_root, "ds_venue_stale", events_stale)
    cfg_stale = cfg.model_copy(
        update={
            "dataset_id": "ds_venue_stale",
            "dataset_manifest_sha256": sha_stale,
            "end_utc": t_stale,
        }
    )
    with pytest.raises(ValueError, match="STALE_VALUATION_PRICE"):
        BacktestEngine(dataset_root=ds_root, replay_root=replay_root).run(cfg_stale, run_id="venue_stale_01")


def test_fee_conversion_provenance_venue_specific_missing_and_stale() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    mark_prices = {
        ("binance", "BNB/USDT"): (Decimal("500"), t0),
        ("kraken", "BNB/USDT"): (Decimal("600"), t0),
    }
    fill_b = PaperFill(
        fill_id="f1",
        order_id="o1",
        exchange_id="binance",
        symbol="ETH/USDT",
        side="buy",
        filled_quantity=Decimal("1"),
        fill_price=Decimal("3000"),
        fee_amount=Decimal("0.1"),
        fee_currency="BNB",
        filled_at=t0,
    )
    fill_k = fill_b.model_copy(update={"fill_id": "f2", "exchange_id": "kraken"})

    rec_b = _convert_fill_fee(fill_b, execution_id="e1", quote_ccy="USDT", mark_prices=mark_prices, at_ts=t0, max_age_seconds=Decimal("5"))
    rec_k = _convert_fill_fee(fill_k, execution_id="e2", quote_ccy="USDT", mark_prices=mark_prices, at_ts=t0, max_age_seconds=Decimal("5"))
    assert rec_b is not None and rec_b.fee_in_quote == Decimal("50")
    assert rec_k is not None and rec_k.fee_in_quote == Decimal("60")
    assert rec_b.source == "venue_mark_price"

    # Missing fee currency on a venue raises UNSUPPORTED_FEE_CURRENCY (never falls back to another venue).
    fill_missing = fill_b.model_copy(update={"fill_id": "f3", "exchange_id": "coinbase"})
    with pytest.raises(ValueError, match="UNSUPPORTED_FEE_CURRENCY"):
        _convert_fill_fee(fill_missing, execution_id="e3", quote_ccy="USDT", mark_prices=mark_prices, at_ts=t0, max_age_seconds=Decimal("5"))

    # Stale fee conversion price raises STALE_FEE_CONVERSION_PRICE.
    with pytest.raises(ValueError, match="STALE_FEE_CONVERSION_PRICE"):
        _convert_fill_fee(fill_b, execution_id="e4", quote_ccy="USDT", mark_prices=mark_prices, at_ts=t0 + timedelta(seconds=10), max_age_seconds=Decimal("5"))


def test_max_open_partitions_enforced_for_many_partitions_one_symbol(tmp_path: Path) -> None:
    events = [
        _snap(
            "binance",
            "BTC/USDT",
            datetime(2026, 9, day, 12, 0, 0, tzinfo=timezone.utc),
            "60000",
            "60001",
            session_id="s1",
            capture_seq=day,
        )
        for day in range(1, 6)
    ]
    manifest_sha = _write_ds(tmp_path, "ds_many_parts", events)

    too_tight = HistoricalDatasetSource(
        tmp_path,
        "ds_many_parts",
        expected_manifest_sha256=manifest_sha,
        limits=ReplayLimits(max_open_partitions=3, max_active_symbols=10),
    )
    with pytest.raises(ReplayLimitExceededError, match="MAX_OPEN_PARTITIONS_EXCEEDED"):
        list(too_tight.verify_and_stream_merged())

    exact_fit = HistoricalDatasetSource(
        tmp_path,
        "ds_many_parts",
        expected_manifest_sha256=manifest_sha,
        limits=ReplayLimits(max_open_partitions=5, max_active_symbols=10),
    )
    assert len(list(exact_fit.verify_and_stream_merged())) == 5


def test_crash_recovery_boundaries_db_ahead_and_checkpoint_ahead(tmp_path: Path) -> None:
    import json
    from app.replay.checkpoint import _compute_checkpoint_sha256

    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", session_id="s1", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "61200", "61210", session_id="s1", capture_seq=2),
        _snap("binance", "BTC/USDT", t0 + timedelta(seconds=1), "60500", "60510", session_id="s1", capture_seq=3),
        _snap("kraken", "BTC/USDT", t0 + timedelta(seconds=1), "60505", "60515", session_id="s1", capture_seq=4),
    ]
    manifest_sha = _write_ds(ds_root, "ds_crash", events)
    cfg = ReplayConfig(
        dataset_id="ds_crash",
        dataset_manifest_sha256=manifest_sha,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        limits=ReplayLimits(max_reorder_buffer_events=20, max_reorder_window_ms=0),
    )
    strategy = CrossExchangeArbitrageEngine(FeeSchedule(), min_profit_percent=Decimal("0.30"))

    def _gen(_env, _ms, _t):
        from app.replay.engine import CandidateSpec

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
                    now=now_ts,
                ),
            )
        ]

    engine = ReplayEngine(
        replay_config=cfg,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy()),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances={
            "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
            "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
        },
        portfolio_id="crash-shared",
        fixed_fee_rate=Decimal("0.001"),
    )
    uninterrupted = engine.run(run_id="crash_full", candidate_generator=_gen)
    paused = engine.run(run_id="crash_res", candidate_generator=_gen, pause_after_events=2)
    assert paused.checkpoint_path is not None

    # Save a copy of the checkpoint representing a point AHEAD of DB.
    ahead_data = json.loads(paused.checkpoint_path.read_text(encoding="utf-8"))
    ahead_data["replay_db_entry_seq"] += 5
    ahead_data["checkpoint_sha256"] = _compute_checkpoint_sha256(ahead_data)
    ahead_ckpt = paused.checkpoint_path.parent / "ckpt_ahead.json"
    ahead_ckpt.write_text(json.dumps(ahead_data), encoding="utf-8")

    with pytest.raises(CheckpointIntegrityError, match="CHECKPOINT_AHEAD_OF_DB_OPERATOR_REQUIRED"):
        engine.resume(run_id="crash_res", checkpoint_path=ahead_ckpt, candidate_generator=_gen)

    # Valid resume completes with identical financial digest as uninterrupted run.
    resumed = engine.resume(run_id="crash_res", checkpoint_path=paused.checkpoint_path, candidate_generator=_gen)
    verify_determinism(
        uninterrupted.financial_output_digest,
        resumed.financial_output_digest,
        replay_spec_id=cfg.to_replay_spec().replay_spec_id,
    )
    assert resumed.events_processed == uninterrupted.events_processed


def _valid_constraints():
    from app.strategies.opportunity import MarketConstraints

    return MarketConstraints(
        min_amount=Decimal("0.0001"),
        min_cost=Decimal("5"),
        amount_precision=Decimal("0.00001"),
        amount_precision_mode="tick_size",
        price_precision=Decimal("0.01"),
        price_precision_mode="tick_size",
    )


def _fee_schedule() -> FeeSchedule:
    return FeeSchedule(
        exchange_taker_fees={
            "binance": Decimal("0.001"),
            "kraken": Decimal("0.001"),
        }
    )


def test_backtest_preserves_fee_conversion_provenance_and_reconciles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=1)
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", session_id="s1", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "61200", "61210", session_id="s1", capture_seq=2),
        _snap("binance", "BTC/USDT", t1, "60500", "60510", session_id="s1", capture_seq=3),
        _snap("kraken", "BTC/USDT", t1, "60505", "60515", session_id="s1", capture_seq=4),
    ]
    manifest_sha = _write_ds(ds_root, "ds_fee_prov", events)

    orig_eval = CrossExchangeArbitrageEngine.evaluate_direction
    constraints = _valid_constraints()
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }

    def _eval_with_rules(self, **kwargs):
        kwargs.setdefault("buy_constraints", constraints)
        kwargs.setdefault("sell_constraints", constraints)
        kwargs.setdefault("available_balances", avail)
        return orig_eval(self, **kwargs)

    monkeypatch.setattr(CrossExchangeArbitrageEngine, "evaluate_direction", _eval_with_rules)

    cfg = BacktestConfig(
        dataset_id="ds_fee_prov",
        dataset_manifest_sha256=manifest_sha,
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        start_utc=t0,
        end_utc=t1,
        initial_balances=avail,
        trade_quote_amount=Decimal("600"),
        min_profit_percent=Decimal("0.30"),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        risk_policy=_policy(),
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        fixed_fee_rate=Decimal("0.001"),
    )
    engine = BacktestEngine(
        dataset_root=ds_root,
        replay_root=replay_root,
        fee_schedule=_fee_schedule(),
    )
    full = engine.run(cfg, run_id="fee_prov_full", portfolio_id="fee-prov-p")

    assert full.executions_count >= 1
    assert full.fee_conversion_records_truncated is False
    assert full.fee_conversion_record_count == len(full.fee_conversion_records)
    assert full.fee_conversion_record_count >= 2  # buy (BTC base fee) + sell (USDT quote fee)

    reconciled_total = sum((r.fee_in_quote for r in full.fee_conversion_records), Decimal("0"))
    assert reconciled_total == full.metrics.total_fees
    sources = {(r.exchange_id, r.fee_currency, r.source) for r in full.fee_conversion_records}
    assert ("binance", "BTC", "fill_execution_price") in sources
    assert ("kraken", "USDT", "quote_currency") in sources
    for rec in full.fee_conversion_records:
        assert rec.execution_id
        assert rec.fill_id
        assert rec.conversion_price > Decimal("0")
        assert rec.timestamp_utc.tzinfo is not None

    # Bounded retention caps stored records without losing exact count or total_fees.
    cfg_capped = cfg.model_copy(update={"max_fee_conversion_records": 1})
    capped = engine.run(cfg_capped, run_id="fee_prov_capped", portfolio_id="fee-prov-p")
    assert len(capped.fee_conversion_records) == 1
    assert capped.fee_conversion_record_count == full.fee_conversion_record_count
    assert capped.fee_conversion_records_truncated is True
    assert capped.metrics.total_fees == full.metrics.total_fees


def test_real_crash_between_db_commit_and_checkpoint_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.database.connection import DatabaseConnection
    from app.database.persistence_service import PersistenceService
    from app.replay.checkpoint import CheckpointManager

    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", session_id="s1", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "61200", "61210", session_id="s1", capture_seq=2),
        _snap("binance", "BTC/USDT", t0 + timedelta(seconds=1), "60500", "60510", session_id="s1", capture_seq=3),
        _snap("kraken", "BTC/USDT", t0 + timedelta(seconds=1), "60505", "60515", session_id="s1", capture_seq=4),
    ]
    manifest_sha = _write_ds(ds_root, "ds_real_crash_1", events)
    cfg = ReplayConfig(
        dataset_id="ds_real_crash_1",
        dataset_manifest_sha256=manifest_sha,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        limits=ReplayLimits(max_reorder_buffer_events=20, max_reorder_window_ms=0),
    )
    fees = _fee_schedule()
    strategy = CrossExchangeArbitrageEngine(fees, min_profit_percent=Decimal("0.30"))
    constraints = _valid_constraints()
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }

    def _gen(_env, _ms, _t):
        from app.replay.engine import CandidateSpec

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

    engine = ReplayEngine(
        replay_config=cfg,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy()),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances=avail,
        portfolio_id="real-crash-1",
        fee_schedule=fees,
        fixed_fee_rate=Decimal("0.001"),
    )

    orig_save = CheckpointManager.save_atomic
    saved_paths: list[Path] = []

    def _fail_on_second(self, checkpoint, *, sequence: int) -> Path:
        if sequence == 1:
            p = orig_save(self, checkpoint, sequence=sequence)
            saved_paths.append(p)
            return p
        # Crash happens AFTER the execution at event 2 has already committed to SQLite.
        raise RuntimeError("SIMULATED_CRASH_BEFORE_CKPT_REPLACE")

    monkeypatch.setattr(CheckpointManager, "save_atomic", _fail_on_second)
    with pytest.raises(RuntimeError, match="SIMULATED_CRASH_BEFORE_CKPT_REPLACE"):
        engine.run(run_id="real_crash_run_1", candidate_generator=_gen, checkpoint_every_events=1)

    assert len(saved_paths) == 1
    assert saved_paths[0].is_file()

    # Confirm the execution really committed to SQLite before the checkpoint crash.
    db_path = saved_paths[0].parent.parent / "replay.db"
    _, committed_hist = PersistenceService(DatabaseConnection(db_path)).load_portfolio_snapshot("real-crash-1")
    assert len(committed_hist) >= 1

    # Resume against the intact earlier checkpoint must detect DB_AHEAD_OF_CHECKPOINT.
    monkeypatch.setattr(CheckpointManager, "save_atomic", orig_save)
    with pytest.raises(CheckpointIntegrityError, match="DB_AHEAD_OF_CHECKPOINT_OPERATOR_REQUIRED"):
        engine.resume(
            run_id="real_crash_run_1",
            checkpoint_path=saved_paths[0],
            candidate_generator=_gen,
        )


def test_real_crash_immediately_after_checkpoint_replace_resumes_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.database.connection import DatabaseConnection
    from app.database.persistence_service import PersistenceService
    from app.replay.checkpoint import CheckpointManager

    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    events = [
        _snap("binance", "BTC/USDT", t0, "59990", "60000", session_id="s1", capture_seq=1),
        _snap("kraken", "BTC/USDT", t0, "61200", "61210", session_id="s1", capture_seq=2),
        _snap("binance", "BTC/USDT", t0 + timedelta(seconds=1), "60500", "60510", session_id="s1", capture_seq=3),
        _snap("kraken", "BTC/USDT", t0 + timedelta(seconds=1), "60505", "60515", session_id="s1", capture_seq=4),
    ]
    manifest_sha = _write_ds(ds_root, "ds_real_crash_2", events)
    cfg = ReplayConfig(
        dataset_id="ds_real_crash_2",
        dataset_manifest_sha256=manifest_sha,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        limits=ReplayLimits(max_reorder_buffer_events=20, max_reorder_window_ms=0),
    )
    fees = _fee_schedule()
    strategy = CrossExchangeArbitrageEngine(fees, min_profit_percent=Decimal("0.30"))
    constraints = _valid_constraints()
    avail = {
        "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
        "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
    }

    def _gen(_env, _ms, _t):
        from app.replay.engine import CandidateSpec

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

    engine = ReplayEngine(
        replay_config=cfg,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(_policy()),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances=avail,
        portfolio_id="real-crash-2",
        fee_schedule=fees,
        fixed_fee_rate=Decimal("0.001"),
    )

    uninterrupted = engine.run(run_id="real_crash_2_full", candidate_generator=_gen)
    assert uninterrupted.executions_persisted >= 1

    orig_save = CheckpointManager.save_atomic
    replaced_paths: list[Path] = []

    def _crash_after_replace(self, checkpoint, *, sequence: int) -> Path:
        p = orig_save(self, checkpoint, sequence=sequence)
        replaced_paths.append(p)
        if sequence == 2:
            # Crash immediately AFTER atomic os.replace() succeeded.
            raise RuntimeError("SIMULATED_CRASH_AFTER_CKPT_REPLACE")
        return p

    monkeypatch.setattr(CheckpointManager, "save_atomic", _crash_after_replace)
    with pytest.raises(RuntimeError, match="SIMULATED_CRASH_AFTER_CKPT_REPLACE"):
        engine.run(run_id="real_crash_2_res", candidate_generator=_gen, checkpoint_every_events=1)

    assert len(replaced_paths) == 2
    assert replaced_paths[-1].is_file()

    # Resume from the matching DB/checkpoint state must succeed without duplicating or skipping.
    monkeypatch.setattr(CheckpointManager, "save_atomic", orig_save)
    resumed = engine.resume(
        run_id="real_crash_2_res",
        checkpoint_path=replaced_paths[-1],
        candidate_generator=_gen,
    )
    assert resumed.status == "completed"
    assert resumed.events_processed == uninterrupted.events_processed
    verify_determinism(
        uninterrupted.financial_output_digest,
        resumed.financial_output_digest,
        replay_spec_id=cfg.to_replay_spec().replay_spec_id,
    )

    # Compare persisted execution counts, portfolio state, and reconciliation directly.
    p_full = PersistenceService(DatabaseConnection(uninterrupted.db_path))
    p_res = PersistenceService(DatabaseConnection(resumed.db_path))
    ledger_full, hist_full = p_full.load_portfolio_snapshot("real-crash-2")
    ledger_res, hist_res = p_res.load_portfolio_snapshot("real-crash-2")
    assert len(hist_res) == len(hist_full) >= 1
    assert ledger_res.reconcile().is_reconciled is True
    assert ledger_full.reconcile().is_reconciled is True
    assert ledger_res.snapshot().total_equity == ledger_full.snapshot().total_equity
