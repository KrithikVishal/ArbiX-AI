"""Comprehensive offline tests for Milestones 6.4–6.4.1 recovery-integrated paper trading session."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.database import (
    DatabaseConnection,
    ExecutionRepository,
    IdempotencyConflictError,
    PersistenceError,
    PersistenceService,
    RecoveryError,
)
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.integration import evaluate_opportunity
from app.risk.models import RiskContext
from app.risk.policy import RiskPolicy
from app.strategies.opportunity import CrossExchangeOpportunity
from app.trading.config import PaperTradingConfig
from app.trading.engine import PaperExecutionRequest
from app.trading.exceptions import (
    ExecutionValidationError,
    InvalidExecutionRequestError,
    PaperTradingDisabledError,
)
from app.trading.portfolio import PortfolioLedger
from app.trading.session import PersistentPaperTradingSession


def _now() -> datetime:
    return datetime(2026, 12, 26, 0, 30, 0, tzinfo=timezone.utc)


def _cfg(*, enabled: bool = True, allow_partial: bool = False) -> PaperTradingConfig:
    return PaperTradingConfig(
        enabled=enabled,
        starting_balance=Decimal("2000") if enabled else None,
        base_currency="USDT",
        fee_mode="exchange_configured",
        max_execution_slippage_percent=Decimal("1.0"),
        allow_partial_fills=allow_partial,
    )


def _fees() -> FeeSchedule:
    return FeeSchedule(
        exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.002")}
    )


def _cross_eval(ts: datetime, *, qty: str = "0.01", net_qty: str = "0.00999"):
    opp = CrossExchangeOpportunity(
        symbol="BTC/USDT",
        base_currency="BTC",
        quote_currency="USDT",
        buy_exchange="binance",
        sell_exchange="kraken",
        requested_quote_amount=Decimal("600"),
        quote_amount_spent=Decimal("600"),
        gross_base_quantity=Decimal(qty),
        net_base_quantity=Decimal(net_qty),
        sell_base_quantity=Decimal(net_qty),
        net_profit=Decimal("15"),
        net_return_percent=Decimal("2.50"),
        data_freshness_status="fresh",
        constraints_status="passed",
        capital_availability_status="available",
        is_mathematically_profitable=True,
        execution_eligibility="eligible",
        detection_timestamp=ts,
    )
    policy = RiskPolicy(
        currency="USDT",
        max_trade_notional=Decimal("1000"),
        max_daily_loss=Decimal("50"),
        max_open_exposure=Decimal("1000"),
        min_net_profit=Decimal("5"),
        min_net_return_percent=Decimal("0.50"),
    )
    ctx = RiskContext(currency="USDT", daily_pnl=Decimal("0"), open_exposure=Decimal("0"))
    return evaluate_opportunity(opp, RiskEngine(policy), ctx, now=ts)


def _books(ts: datetime) -> list[OrderBookSnapshot]:
    return [
        OrderBookSnapshot(
            exchange="binance",
            symbol="BTC/USDT",
            bids=(OrderBookLevel(price=Decimal("59900"), quantity=Decimal("1")),),
            asks=(OrderBookLevel(price=Decimal("60000"), quantity=Decimal("1")),),
            timestamp=ts,
        ),
        OrderBookSnapshot(
            exchange="kraken",
            symbol="BTC/USDT",
            bids=(OrderBookLevel(price=Decimal("61500"), quantity=Decimal("1")),),
            asks=(OrderBookLevel(price=Decimal("61600"), quantity=Decimal("1")),),
            timestamp=ts,
        ),
    ]


class TestSessionStartupAndRecovery:
    def test_start_new_rejects_disabled_and_never_overwrites_existing(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "startup.db"
        ts = _now()
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            with pytest.raises(PaperTradingDisabledError):
                PersistentPaperTradingSession.start_new(
                    config=_cfg(enabled=False),
                    persistence=svc,
                    portfolio_id="p-new",
                    initial_balances={"binance": {"USDT": Decimal("1000")}},
                    created_at=ts,
                )

            session = PersistentPaperTradingSession.start_new(
                config=_cfg(),
                persistence=svc,
                portfolio_id="p-new",
                initial_balances={"binance": {"USDT": Decimal("1000")}},
                created_at=ts,
                fee_schedule=_fees(),
            )
            assert session.portfolio_id == "p-new"
            assert session.execution_history == ()

            with pytest.raises(PersistenceError, match="already exists"):
                PersistentPaperTradingSession.start_new(
                    config=_cfg(),
                    persistence=svc,
                    portfolio_id="p-new",
                    initial_balances={"binance": {"USDT": Decimal("99999")}},
                    created_at=ts,
                    fee_schedule=_fees(),
                )
            assert session.snapshot(now=ts).balances["binance:USDT"].total == Decimal("1000")

    def test_recover_nonexistent_portfolio_fails_explicitly(self, tmp_path: Path) -> None:
        db_path = tmp_path / "missing.db"
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            with pytest.raises(RecoveryError, match="PORTFOLIO_NOT_FOUND"):
                PersistentPaperTradingSession.recover(
                    config=_cfg(),
                    persistence=svc,
                    portfolio_id="ghost-portfolio",
                    fee_schedule=_fees(),
                )
            with pytest.raises(RecoveryError, match="PORTFOLIO_NOT_FOUND"):
                svc.load_portfolio("ghost-portfolio")

    def test_restart_after_single_and_multiple_executions_and_idempotent_repeated_recovery(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "restart.db"
        t1 = _now()
        t2 = t1 + timedelta(seconds=5)

        with DatabaseConnection(db_path) as db1:
            svc1 = PersistenceService(db1)
            s1 = PersistentPaperTradingSession.start_new(
                config=_cfg(),
                persistence=svc1,
                portfolio_id="p-restart-64",
                initial_balances={
                    "binance": {"USDT": Decimal("2000")},
                    "kraken": {"BTC": Decimal("0.05")},
                },
                created_at=t1,
                fee_schedule=_fees(),
            )
            r1 = s1.execute_approved(
                PaperExecutionRequest(
                    opportunity_id="opp-1", risk_decision=_cross_eval(t1), requested_at=t1
                ),
                order_books=_books(t1),
                execution_id="exec-1",
                executed_at=t1,
            )
            assert r1.lifecycle_stage == "persisted"
            assert r1.replayed is False
            assert r1.execution.status == "completed"

            r2 = s1.execute_approved(
                PaperExecutionRequest(
                    opportunity_id="opp-2", risk_decision=_cross_eval(t2), requested_at=t2
                ),
                order_books=_books(t2),
                execution_id="exec-2",
                executed_at=t2,
            )
            assert r2.lifecycle_stage == "persisted"
            assert r2.replayed is False

            before_internal = s1.export_state()
            before_history = s1.execution_history
            before_entry_count = len(s1.entries)

        with DatabaseConnection(db_path) as db2:
            svc2 = PersistenceService(db2)
            s2 = PersistentPaperTradingSession.recover(
                config=_cfg(),
                persistence=svc2,
                portfolio_id="p-restart-64",
                fee_schedule=_fees(),
            )
            assert s2.export_state() == before_internal
            assert s2.execution_history == before_history
            assert s2.reconcile(checked_at=t2).is_reconciled is True

        with DatabaseConnection(db_path) as db3:
            svc3 = PersistenceService(db3)
            s3 = PersistentPaperTradingSession.recover(
                config=_cfg(),
                persistence=svc3,
                portfolio_id="p-restart-64",
                fee_schedule=_fees(),
            )
            assert len(s3.entries) == before_entry_count
            assert s3.export_state() == before_internal
            assert s3.execution_history == before_history


class TestRestartDuplicateAndFailureSafety:
    def test_duplicate_execution_and_duplicate_fill_after_restart(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "dup_restart.db"
        ts = _now()

        with DatabaseConnection(db_path) as db1:
            svc1 = PersistenceService(db1)
            s1 = PersistentPaperTradingSession.start_new(
                config=_cfg(),
                persistence=svc1,
                portfolio_id="p-dup-64",
                initial_balances={
                    "binance": {"USDT": Decimal("2000")},
                    "kraken": {"BTC": Decimal("0.05")},
                },
                created_at=ts,
                fee_schedule=_fees(),
            )
            req = PaperExecutionRequest(
                opportunity_id="opp-dup", risk_decision=_cross_eval(ts), requested_at=ts
            )
            first = s1.execute_approved(
                req, order_books=_books(ts), execution_id="exec-dup-1", executed_at=ts
            )
            assert first.replayed is False
            entry_count = len(s1.entries)
            bal_before = s1.snapshot(now=ts).balances["binance:USDT"].total

        with DatabaseConnection(db_path) as db2:
            svc2 = PersistenceService(db2)
            s2 = PersistentPaperTradingSession.recover(
                config=_cfg(),
                persistence=svc2,
                portfolio_id="p-dup-64",
                fee_schedule=_fees(),
            )
            replay = s2.execute_approved(
                req, order_books=_books(ts), execution_id="exec-dup-1", executed_at=ts
            )
            assert replay.replayed is True
            assert replay.lifecycle_stage == "persisted"
            assert replay.execution == first.execution
            assert len(s2.execution_history) == 1
            assert len(s2.entries) == entry_count
            assert s2.snapshot(now=ts).balances["binance:USDT"].total == bal_before

            with pytest.raises(IdempotencyConflictError, match="IDEMPOTENCY_CONFLICT"):
                s2.execute_approved(
                    PaperExecutionRequest(
                        opportunity_id="opp-other",
                        risk_decision=_cross_eval(ts),
                        requested_at=ts,
                    ),
                    order_books=_books(ts),
                    execution_id="exec-dup-1",
                    executed_at=ts,
                )

            with pytest.raises(ExecutionValidationError, match="DUPLICATE_FILL_SETTLEMENT"):
                s2.execute_approved(
                    req, order_books=_books(ts), execution_id="exec-new-same-fills", executed_at=ts
                )
            assert len(s2.execution_history) == 1
            assert len(s2.entries) == entry_count
            assert s2.reconcile(checked_at=ts).is_reconciled is True

    def test_failed_persistence_leaves_in_memory_session_and_history_unchanged(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "persist_fail.db"
        ts = _now()

        with DatabaseConnection(db_path) as db:
            exec_repo = ExecutionRepository()
            svc = PersistenceService(db, execution_repo=exec_repo)
            session = PersistentPaperTradingSession.start_new(
                config=_cfg(),
                persistence=svc,
                portfolio_id="p-pfail-64",
                initial_balances={
                    "binance": {"USDT": Decimal("2000")},
                    "kraken": {"BTC": Decimal("0.05")},
                },
                created_at=ts,
                fee_schedule=_fees(),
            )
            before_state = session.export_state()

            original_insert = exec_repo.insert_execution

            def _boom(*args: object, **kwargs: object) -> None:
                raise PersistenceError("simulated DB write failure")

            exec_repo.insert_execution = _boom  # type: ignore[method-assign]
            with pytest.raises(PersistenceError, match="simulated DB write failure"):
                session.execute_approved(
                    PaperExecutionRequest(
                        opportunity_id="opp-fail-64",
                        risk_decision=_cross_eval(ts),
                        requested_at=ts,
                    ),
                    order_books=_books(ts),
                    execution_id="exec-fail-64",
                    executed_at=ts,
                )

            assert session.export_state() == before_state
            assert session.execution_history == ()
            assert svc.list_executions("p-pfail-64") == []

            exec_repo.insert_execution = original_insert  # type: ignore[method-assign]
            recovered_exec = session.execute_approved(
                PaperExecutionRequest(
                    opportunity_id="opp-fail-64",
                    risk_decision=_cross_eval(ts),
                    requested_at=ts,
                ),
                order_books=_books(ts),
                execution_id="exec-fail-64",
                executed_at=ts,
            )
            assert recovered_exec.lifecycle_stage == "persisted"
            assert recovered_exec.replayed is False
            assert len(session.execution_history) == 1
            assert session.reconcile(checked_at=ts).is_reconciled is True

    def test_recovery_rejects_corrupted_database_state(self, tmp_path: Path) -> None:
        db_path = tmp_path / "corrupt_64.db"
        ts = _now()

        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            session = PersistentPaperTradingSession.start_new(
                config=_cfg(),
                persistence=svc,
                portfolio_id="p-bad-64",
                initial_balances={"binance": {"USDT": Decimal("1000")}},
                created_at=ts,
                fee_schedule=_fees(),
            )
            assert session.portfolio_id == "p-bad-64"
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE portfolio_balances SET total = '5000', available = '5000' "
                    "WHERE portfolio_id = 'p-bad-64';"
                )

        with DatabaseConnection(db_path) as db2:
            svc2 = PersistenceService(db2)
            with pytest.raises(RecoveryError):
                PersistentPaperTradingSession.recover(
                    config=_cfg(),
                    persistence=svc2,
                    portfolio_id="p-bad-64",
                    fee_schedule=_fees(),
                )


class TestMilestone641ConstructionAndAtomicRecovery:
    """Regression tests for Milestone 6.4.1 factory-controlled construction and read-snapshot recovery."""

    def test_direct_construction_and_forged_ledger_are_rejected(self, tmp_path: Path) -> None:
        db_path = tmp_path / "factory.db"
        ts = _now()
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            valid = PersistentPaperTradingSession.start_new(
                config=_cfg(),
                persistence=svc,
                portfolio_id="p-factory",
                initial_balances={"binance": {"USDT": Decimal("1000")}},
                created_at=ts,
                fee_schedule=_fees(),
            )
            # Public API does not expose mutable PortfolioLedger
            assert not hasattr(valid, "portfolio_ledger")

            # Forged ledger with matching portfolio_id and entry_seq
            forged = PortfolioLedger(
                "p-factory",
                {"binance": {"USDT": Decimal("999999")}},
                created_at=ts,
            )
            assert forged.export_internal_state()["entry_seq"] == valid.export_state()["entry_seq"]

            with pytest.raises(InvalidExecutionRequestError, match="start_new"):
                PersistentPaperTradingSession(
                    config=_cfg(),
                    persistence=svc,
                    portfolio_ledger=forged,
                    fee_schedule=_fees(),
                )

    def test_recovery_uses_consistent_read_snapshot_despite_concurrent_commit(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "snapshot.db"
        t1 = _now()
        t2 = t1 + timedelta(seconds=5)

        with DatabaseConnection(db_path) as db_writer, DatabaseConnection(db_path) as db_reader:
            writer_svc = PersistenceService(db_writer)
            reader_svc = PersistenceService(db_reader)

            writer_session = PersistentPaperTradingSession.start_new(
                config=_cfg(),
                persistence=writer_svc,
                portfolio_id="p-snap",
                initial_balances={
                    "binance": {"USDT": Decimal("2000")},
                    "kraken": {"BTC": Decimal("0.05")},
                },
                created_at=t1,
                fee_schedule=_fees(),
            )
            writer_session.execute_approved(
                PaperExecutionRequest(
                    opportunity_id="opp-s1", risk_decision=_cross_eval(t1), requested_at=t1
                ),
                order_books=_books(t1),
                execution_id="exec-s1",
                executed_at=t1,
            )

            # Inject a concurrent commit on db_writer right after reader starts
            # loading portfolio_state (inside reader's BEGIN; read snapshot).
            original_list_executions = reader_svc._execution_repo.list_executions
            concurrent_committed = False

            def _list_with_concurrent_write(conn, portfolio_id: str):
                nonlocal concurrent_committed
                if not concurrent_committed:
                    concurrent_committed = True
                    writer_session.execute_approved(
                        PaperExecutionRequest(
                            opportunity_id="opp-s2",
                            risk_decision=_cross_eval(t2),
                            requested_at=t2,
                        ),
                        order_books=_books(t2),
                        execution_id="exec-s2",
                        executed_at=t2,
                    )
                return original_list_executions(conn, portfolio_id)

            reader_svc._execution_repo.list_executions = _list_with_concurrent_write  # type: ignore[method-assign]

            # Under a single WAL read snapshot, reader MUST see ONLY exec-s1 consistently
            # (both ledger state AND execution_history match snapshot 1 — no mixed result!).
            recovered = PersistentPaperTradingSession.recover(
                config=_cfg(),
                persistence=reader_svc,
                portfolio_id="p-snap",
                fee_schedule=_fees(),
            )
            assert concurrent_committed is True
            assert [e.execution_id for e in recovered.execution_history] == ["exec-s1"]
            assert recovered.snapshot(now=t1).balances["binance:USDT"].total == Decimal("1400")
            assert recovered.reconcile(checked_at=t1).is_reconciled is True

            # Subsequent fresh recovery sees both exec-s1 and exec-s2 consistently
            reader_svc._execution_repo.list_executions = original_list_executions  # type: ignore[method-assign]
            recovered2 = PersistentPaperTradingSession.recover(
                config=_cfg(),
                persistence=reader_svc,
                portfolio_id="p-snap",
                fee_schedule=_fees(),
            )
            assert [e.execution_id for e in recovered2.execution_history] == [
                "exec-s1",
                "exec-s2",
            ]
            assert recovered2.snapshot(now=t2).balances["binance:USDT"].total == Decimal("800")

    def test_recovery_uses_read_only_deferred_transaction(self, tmp_path: Path) -> None:
        db_path = tmp_path / "readonly.db"
        ts = _now()
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            PersistentPaperTradingSession.start_new(
                config=_cfg(),
                persistence=svc,
                portfolio_id="p-ro",
                initial_balances={"binance": {"USDT": Decimal("500")}},
                created_at=ts,
                fee_schedule=_fees(),
            )

            seen_begins: list[str] = []
            real_conn = db.connect()

            class _SpyConn:
                @property
                def in_transaction(self) -> bool:
                    return real_conn.in_transaction

                def execute(self, sql: str, parameters: object = ()):
                    stripped = sql.strip().upper()
                    if stripped.startswith("BEGIN"):
                        seen_begins.append(stripped)
                    return real_conn.execute(sql, parameters)  # type: ignore[arg-type]

            db._conn = _SpyConn()  # type: ignore[assignment]
            try:
                recovered = PersistentPaperTradingSession.recover(
                    config=_cfg(),
                    persistence=svc,
                    portfolio_id="p-ro",
                    fee_schedule=_fees(),
                )
            finally:
                db._conn = real_conn

            assert recovered.portfolio_id == "p-ro"
            assert "BEGIN;" in seen_begins
            assert not any("IMMEDIATE" in b for b in seen_begins)
