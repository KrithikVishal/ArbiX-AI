"""Comprehensive offline tests for Milestone 6.3 durable SQLite persistence and recovery."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.database import (
    DatabaseConnection,
    ExecutionRepository,
    IdempotencyConflictError,
    LedgerRepository,
    Migration,
    PersistenceError,
    PersistenceService,
    PortfolioRepository,
    RecoveryError,
    SCHEMA_VERSION_1,
    datetime_to_utc_text,
    decimal_to_text,
    get_current_schema_version,
    run_migrations,
    text_to_decimal,
    text_to_utc_datetime,
)
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.integration import evaluate_opportunity
from app.risk.models import RiskContext
from app.risk.policy import RiskPolicy
from app.strategies.opportunity import CrossExchangeOpportunity
from app.trading.config import PaperTradingConfig
from app.trading.engine import PaperExecutionRequest
from app.trading.models import PaperOrder
from app.trading.portfolio import PortfolioLedger


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _cross_eval(ts: datetime | None = None):
    ref = ts or _now()
    opp = CrossExchangeOpportunity(
        symbol="BTC/USDT",
        base_currency="BTC",
        quote_currency="USDT",
        buy_exchange="binance",
        sell_exchange="kraken",
        requested_quote_amount=Decimal("600"),
        quote_amount_spent=Decimal("600"),
        gross_base_quantity=Decimal("0.01"),
        net_base_quantity=Decimal("0.00999"),
        sell_base_quantity=Decimal("0.00999"),
        net_profit=Decimal("15"),
        net_return_percent=Decimal("2.50"),
        data_freshness_status="fresh",
        constraints_status="passed",
        capital_availability_status="available",
        is_mathematically_profitable=True,
        execution_eligibility="eligible",
        detection_timestamp=ref,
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
    return evaluate_opportunity(opp, RiskEngine(policy), ctx, now=ref)


def _books(
    ts: datetime,
    *,
    binance_ask_qty: str = "1",
    kraken_bid_qty: str = "1",
) -> list[OrderBookSnapshot]:
    return [
        OrderBookSnapshot(
            exchange="binance",
            symbol="BTC/USDT",
            bids=(OrderBookLevel(price=Decimal("59900"), quantity=Decimal("1")),),
            asks=(OrderBookLevel(price=Decimal("60000"), quantity=Decimal(binance_ask_qty)),),
            timestamp=ts,
        ),
        OrderBookSnapshot(
            exchange="kraken",
            symbol="BTC/USDT",
            bids=(OrderBookLevel(price=Decimal("61500"), quantity=Decimal(kraken_bid_qty)),),
            asks=(OrderBookLevel(price=Decimal("61600"), quantity=Decimal("1")),),
            timestamp=ts,
        ),
    ]


def _cfg(*, allow_partial: bool = False) -> PaperTradingConfig:
    return PaperTradingConfig(
        enabled=True,
        starting_balance=Decimal("1000"),
        base_currency="USDT",
        fee_mode="exchange_configured",
        max_execution_slippage_percent=Decimal("1.0"),
        allow_partial_fills=allow_partial,
    )


def _fees() -> FeeSchedule:
    return FeeSchedule(
        exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.002")}
    )


class TestSerializationPrecision:
    @pytest.mark.parametrize(
        "value",
        [
            Decimal("0.000000000000123456789"),
            Decimal("60060.060060060060060060"),
            Decimal("999999999999.123456789"),
            Decimal("0"),
            Decimal("-42.000000000000000001"),
        ],
    )
    def test_decimal_text_round_trip_is_exact(self, value: Decimal) -> None:
        encoded = decimal_to_text(value)
        assert isinstance(encoded, str)
        decoded = text_to_decimal(encoded)
        assert decoded == value
        assert str(decoded) == str(value)

    def test_timestamp_utc_round_trip(self) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        dt = datetime(2026, 12, 25, 17, 30, 15, 123456, tzinfo=ist)
        encoded = datetime_to_utc_text(dt)
        decoded = text_to_utc_datetime(encoded)
        assert decoded.tzinfo == timezone.utc
        assert decoded == dt.astimezone(timezone.utc)


class TestMigrations:
    def test_initializes_schema_and_rolls_back_failed_migration(self, tmp_path: Path) -> None:
        db_path = tmp_path / "mig.db"
        with DatabaseConnection(db_path) as db:
            applied = run_migrations(db)
            assert applied == [SCHEMA_VERSION_1]
            assert get_current_schema_version(db.connect()) == SCHEMA_VERSION_1
            # Re-running is idempotent
            assert run_migrations(db) == []

            def _failing_v2(conn: sqlite3.Connection) -> None:
                conn.execute("CREATE TABLE temp_should_rollback (id INTEGER PRIMARY KEY);")
                raise RuntimeError("boom during migration")

            bad_mig = (
                Migration(
                    version=2,
                    description="failing migration",
                    apply=_failing_v2,
                ),
            )
            with pytest.raises(RuntimeError, match="boom"):
                run_migrations(db, migrations=bad_mig)

            assert get_current_schema_version(db.connect()) == SCHEMA_VERSION_1
            table = db.connect().execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='temp_should_rollback';"
            ).fetchone()
            assert table is None


class TestPersistenceAndRecovery:
    def test_persists_high_precision_portfolio_and_recovers_after_restart(self, tmp_path: Path) -> None:
        db_path = tmp_path / "arbix_test.db"
        ts = _now()
        tiny = Decimal("0.000000000000123456789")
        huge = Decimal("999999999999.123456789")

        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            svc.initialize()
            ledger = PortfolioLedger(
                "p-restart",
                {
                    "binance": {"USDT": huge, "BTC": tiny},
                    "kraken": {"BTC": Decimal("0.05")},
                },
                created_at=ts,
            )
            # Also reserve funds to verify active reservation recovery
            reserve_order = PaperOrder(
                order_id="res-ord-1",
                opportunity_id="opp-res",
                exchange_id="binance",
                symbol="BTC/USDT",
                side="buy",
                order_type="market",
                requested_quantity=Decimal("0.001"),
                status="pending",
                created_at=ts,
                updated_at=ts,
            )
            ledger.reserve_for_order(
                reserve_order,
                estimated_price=Decimal("60000"),
                fee_rate=Decimal("0.001"),
                execution_id="exec-res",
                timestamp=ts,
            )
            svc.save_initial_portfolio(ledger)

            # Execute a real simulated cross-exchange arbitrage
            evaluated = _cross_eval(ts)
            req = PaperExecutionRequest(
                opportunity_id="opp-persist-1",
                risk_decision=evaluated,
                requested_at=ts,
            )
            exec_res, _state, replayed = svc.execute_and_persist(
                config=_cfg(),
                request=req,
                live_ledger=ledger,
                order_books=_books(ts),
                execution_id="exec-persist-1",
                executed_at=ts,
                fee_schedule=_fees(),
            )
            assert exec_res.status == "completed"
            assert replayed is False
            before_state = ledger.export_internal_state()

        # Reopen fresh connection (simulating process restart)
        with DatabaseConnection(db_path) as db2:
            svc2 = PersistenceService(db2)
            recovered = svc2.load_portfolio("p-restart")
            after_state = recovered.export_internal_state()

            assert recovered.reconcile(checked_at=ts).is_reconciled is True
            assert after_state["initial_balances"] == before_state["initial_balances"]
            assert after_state["balances"] == before_state["balances"]
            assert after_state["positions"] == before_state["positions"]
            assert after_state["reservations"] == before_state["reservations"]
            assert after_state["settled_fill_ids"] == before_state["settled_fill_ids"]
            assert after_state["entry_seq"] == before_state["entry_seq"]
            assert after_state["entries"] == before_state["entries"]
            assert recovered.get_reserved_amount("res-ord-1") == Decimal("60.000")

            loaded_exec = svc2.load_execution("p-restart", "exec-persist-1")
            assert loaded_exec == exec_res
            assert len(svc2.list_executions("p-restart")) == 1

    def test_recover_after_partial_and_failed_with_exposure_executions(self, tmp_path: Path) -> None:
        db_path = tmp_path / "partial_fail.db"
        ts = _now()

        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            svc.initialize()
            ledger = PortfolioLedger(
                "p-pf",
                {"binance": {"USDT": Decimal("2000")}, "kraken": {"BTC": Decimal("0.05")}},
                created_at=ts,
            )
            svc.save_initial_portfolio(ledger)

            # 1) Partial execution
            evaluated = _cross_eval(ts)
            e_part, _, _ = svc.execute_and_persist(
                config=_cfg(allow_partial=True),
                request=PaperExecutionRequest(
                    opportunity_id="opp-part", risk_decision=evaluated, requested_at=ts
                ),
                live_ledger=ledger,
                order_books=_books(ts, binance_ask_qty="0.006", kraken_bid_qty="0.004"),
                execution_id="exec-part",
                executed_at=ts,
                fee_schedule=_fees(),
            )
            assert e_part.status == "partially_executed"
            assert e_part.execution_outcome == "partial_with_exposure"

            # 2) Failed execution with actual first-leg fill
            e_fail, _, _ = svc.execute_and_persist(
                config=_cfg(allow_partial=False),
                request=PaperExecutionRequest(
                    opportunity_id="opp-fail", risk_decision=evaluated, requested_at=ts
                ),
                live_ledger=ledger,
                order_books=_books(ts, binance_ask_qty="1", kraken_bid_qty="0.001"),
                execution_id="exec-fail",
                executed_at=ts,
                fee_schedule=_fees(),
            )
            assert e_fail.status == "failed"
            assert e_fail.execution_outcome == "failed_with_exposure"

        with DatabaseConnection(db_path) as db2:
            svc2 = PersistenceService(db2)
            recovered = svc2.load_portfolio("p-pf")
            assert recovered.reconcile(checked_at=ts).is_reconciled is True
            assert len(svc2.list_executions("p-pf")) == 2

    def test_recovery_rejects_corrupted_balance_or_missing_portfolio(self, tmp_path: Path) -> None:
        db_path = tmp_path / "corrupt.db"
        ts = _now()
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            svc.initialize()

            with pytest.raises(RecoveryError, match="PORTFOLIO_NOT_FOUND"):
                svc.load_portfolio("does-not-exist")

            ledger = PortfolioLedger("p-c", {"binance": {"USDT": Decimal("100")}}, created_at=ts)
            svc.save_initial_portfolio(ledger)
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE portfolio_balances SET total = '999', available = '999' WHERE portfolio_id = 'p-c';"
                )
            with pytest.raises(RecoveryError, match="RECOVERY_RECONCILIATION_FAILED"):
                svc.load_portfolio("p-c")


class TestIdempotency:
    def test_identical_replay_returns_existing_without_double_settlement(self, tmp_path: Path) -> None:
        db_path = tmp_path / "idem.db"
        ts = _now()
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            svc.initialize()
            ledger = PortfolioLedger(
                "p-idem",
                {"binance": {"USDT": Decimal("1000")}, "kraken": {"BTC": Decimal("0.02")}},
                created_at=ts,
            )
            svc.save_initial_portfolio(ledger)
            evaluated = _cross_eval(ts)
            req = PaperExecutionRequest(
                opportunity_id="opp-idem", risk_decision=evaluated, requested_at=ts
            )

            exec1, state1, replayed1 = svc.execute_and_persist(
                config=_cfg(),
                request=req,
                live_ledger=ledger,
                order_books=_books(ts),
                execution_id="exec-idem-1",
                executed_at=ts,
                fee_schedule=_fees(),
            )
            assert replayed1 is False
            bal_after_first = state1.balances["binance:USDT"].total
            entries_after_first = len(ledger.entries)

            # Retry identical execution_id and payload
            exec2, state2, replayed2 = svc.execute_and_persist(
                config=_cfg(),
                request=req,
                live_ledger=ledger,
                order_books=_books(ts),
                execution_id="exec-idem-1",
                executed_at=ts,
                fee_schedule=_fees(),
            )
            assert replayed2 is True
            assert exec2 == exec1
            assert state2.balances["binance:USDT"].total == bal_after_first
            assert len(ledger.entries) == entries_after_first

            # Conflicting payload with same execution_id must fail
            with pytest.raises(IdempotencyConflictError, match="IDEMPOTENCY_CONFLICT"):
                svc.execute_and_persist(
                    config=_cfg(),
                    request=PaperExecutionRequest(
                        opportunity_id="opp-different", risk_decision=evaluated, requested_at=ts
                    ),
                    live_ledger=ledger,
                    order_books=_books(ts),
                    execution_id="exec-idem-1",
                    executed_at=ts,
                    fee_schedule=_fees(),
                )
            assert len(ledger.entries) == entries_after_first
            assert ledger.reconcile(checked_at=ts).is_reconciled is True


class TestAtomicRollbackOnDatabaseFailure:
    @pytest.mark.parametrize(
        "fail_stage",
        [
            "insert_execution",
            "insert_entries",
            "replace_balances",
            "replace_positions",
            "upsert_metadata",
        ],
    )
    def test_injected_db_failure_rolls_back_and_leaves_live_ledger_unchanged(
        self, tmp_path: Path, fail_stage: str
    ) -> None:
        db_path = tmp_path / f"fail_{fail_stage}.db"
        ts = _now()
        with DatabaseConnection(db_path) as db:
            exec_repo = ExecutionRepository()
            port_repo = PortfolioRepository()
            ledger_repo = LedgerRepository()
            svc = PersistenceService(
                db,
                execution_repo=exec_repo,
                portfolio_repo=port_repo,
                ledger_repo=ledger_repo,
            )
            svc.initialize()
            ledger = PortfolioLedger(
                "p-fail",
                {"binance": {"USDT": Decimal("1000")}, "kraken": {"BTC": Decimal("0.02")}},
                created_at=ts,
            )
            svc.save_initial_portfolio(ledger)
            before_internal = ledger.export_internal_state()

            class _Boom(PersistenceError):
                pass

            def _raise(*args: object, **kwargs: object) -> None:
                raise _Boom(f"Injected failure at {fail_stage}")

            if fail_stage == "insert_execution":
                exec_repo.insert_execution = _raise  # type: ignore[method-assign]
            elif fail_stage == "insert_entries":
                ledger_repo.insert_entries = _raise  # type: ignore[method-assign]
            elif fail_stage == "replace_balances":
                port_repo.replace_balances = _raise  # type: ignore[method-assign]
            elif fail_stage == "replace_positions":
                port_repo.replace_positions = _raise  # type: ignore[method-assign]
            elif fail_stage == "upsert_metadata":
                port_repo.upsert_portfolio_metadata = _raise  # type: ignore[method-assign]

            evaluated = _cross_eval(ts)
            req = PaperExecutionRequest(
                opportunity_id="opp-boom", risk_decision=evaluated, requested_at=ts
            )
            with pytest.raises(_Boom):
                svc.execute_and_persist(
                    config=_cfg(),
                    request=req,
                    live_ledger=ledger,
                    order_books=_books(ts),
                    execution_id="exec-boom",
                    executed_at=ts,
                    fee_schedule=_fees(),
                )

            # Live in-memory ledger is 100% untouched
            assert ledger.export_internal_state() == before_internal
            # DB has zero persisted execution/order/fill rows from the failed tx
            assert svc.list_executions("p-fail") == []
            assert ledger.reconcile(checked_at=ts).is_reconciled is True


class TestMilestone631Blockers:
    """Regression tests for the three Milestone 6.3.1 review blockers."""

    def test_commit_failure_rolls_back_safely_and_preserves_original_error(
        self, tmp_path: Path
    ) -> None:
        from app.database import ConcurrencyConflictError  # noqa: F401

        db_path = tmp_path / "commit_fail.db"
        ts = _now()

        class _CommitFailProxy:
            def __init__(self, real_conn: sqlite3.Connection, *, fail_rollback: bool = False) -> None:
                self._real = real_conn
                self.rollback_called = False
                self._fail_rollback = fail_rollback

            @property
            def in_transaction(self) -> bool:
                return self._real.in_transaction

            def execute(self, sql: str, parameters: object = ()) -> sqlite3.Cursor:
                normalized = sql.strip().upper()
                if normalized.startswith("COMMIT"):
                    raise sqlite3.OperationalError("simulated disk full during COMMIT")
                if normalized.startswith("ROLLBACK"):
                    self.rollback_called = True
                    if self._fail_rollback:
                        raise sqlite3.OperationalError("rollback also failed")
                    return self._real.execute(sql, parameters)  # type: ignore[arg-type]
                return self._real.execute(sql, parameters)  # type: ignore[arg-type]

            def close(self) -> None:
                self._real.close()

        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            svc.initialize()
            ledger = PortfolioLedger(
                "p-cf",
                {"binance": {"USDT": Decimal("1000")}, "kraken": {"BTC": Decimal("0.02")}},
                created_at=ts,
            )
            svc.save_initial_portfolio(ledger)
            before_state = ledger.export_internal_state()

            # 1) COMMIT fails, ROLLBACK succeeds -> original error raised, tx closed, state intact
            real_conn = db.connect()
            proxy = _CommitFailProxy(real_conn, fail_rollback=False)
            db._conn = proxy  # type: ignore[assignment]
            try:
                with pytest.raises(sqlite3.OperationalError, match="disk full during COMMIT"):
                    svc.execute_and_persist(
                        config=_cfg(),
                        request=PaperExecutionRequest(
                            opportunity_id="opp-cf-1",
                            risk_decision=_cross_eval(ts),
                            requested_at=ts,
                        ),
                        live_ledger=ledger,
                        order_books=_books(ts),
                        execution_id="exec-cf-1",
                        executed_at=ts,
                        fee_schedule=_fees(),
                    )
                assert proxy.rollback_called is True
                assert real_conn.in_transaction is False
            finally:
                db._conn = real_conn

            assert ledger.export_internal_state() == before_state
            assert svc.list_executions("p-cf") == []

            # 2) COMMIT fails AND ROLLBACK fails -> original COMMIT error is NOT masked
            proxy2 = _CommitFailProxy(real_conn, fail_rollback=True)
            db._conn = proxy2  # type: ignore[assignment]
            try:
                with pytest.raises(sqlite3.OperationalError, match="disk full during COMMIT"):
                    with db.transaction() as tx:
                        tx.execute(
                            "UPDATE portfolios SET entry_seq = 999 WHERE portfolio_id = 'p-cf';"
                        )
                assert proxy2.rollback_called is True
            finally:
                db._conn = real_conn
                if real_conn.in_transaction:
                    real_conn.execute("ROLLBACK;")

    def _seed_executed_db(self, db_path: Path, ts: datetime) -> None:
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            svc.initialize()
            ledger = PortfolioLedger(
                "p-rec-deep",
                {"binance": {"USDT": Decimal("2000")}, "kraken": {"BTC": Decimal("0.05")}},
                created_at=ts,
            )
            reserve_order = PaperOrder(
                order_id="res-active-1",
                opportunity_id="opp-res",
                exchange_id="binance",
                symbol="BTC/USDT",
                side="buy",
                order_type="market",
                requested_quantity=Decimal("0.001"),
                status="pending",
                created_at=ts,
                updated_at=ts,
            )
            ledger.reserve_for_order(
                reserve_order,
                estimated_price=Decimal("60000"),
                fee_rate=Decimal("0.001"),
                execution_id="exec-res",
                timestamp=ts,
            )
            svc.save_initial_portfolio(ledger)
            svc.execute_and_persist(
                config=_cfg(),
                request=PaperExecutionRequest(
                    opportunity_id="opp-seed-1",
                    risk_decision=_cross_eval(ts),
                    requested_at=ts,
                ),
                live_ledger=ledger,
                order_books=_books(ts),
                execution_id="exec-seed-1",
                executed_at=ts,
                fee_schedule=_fees(),
            )

    @pytest.mark.parametrize(
        "corrupt_sql,expected_match",
        [
            (
                "UPDATE portfolio_positions SET cost_basis = '9999' WHERE portfolio_id = 'p-rec-deep' AND exchange_id = 'binance';",
                "POSITION_RECONSTRUCTION_MISMATCH|POSITION_AVG_PRICE_MISMATCH",
            ),
            (
                "UPDATE portfolio_positions SET realized_pnl = '123' WHERE portfolio_id = 'p-rec-deep' AND exchange_id = 'binance';",
                "POSITION_RECONSTRUCTION_MISMATCH|REALIZED_PNL_MISMATCH",
            ),
            (
                "UPDATE portfolio_reservations SET amount = '1' WHERE portfolio_id = 'p-rec-deep' AND order_id = 'res-active-1';",
                "RESERVATION_MISMATCH",
            ),
            (
                "INSERT INTO portfolio_settled_fills (portfolio_id, fill_id) VALUES ('p-rec-deep', 'ghost-fill-999');",
                "SETTLED_FILL_MISMATCH",
            ),
            (
                "DELETE FROM portfolio_settled_fills WHERE portfolio_id = 'p-rec-deep';",
                "SETTLED_FILL_MISMATCH",
            ),
            (
                "UPDATE portfolios SET entry_seq = 1 WHERE portfolio_id = 'p-rec-deep';",
                "INVALID_ENTRY_SEQUENCE",
            ),
            (
                "UPDATE portfolio_initial_balances SET amount = '5000' WHERE portfolio_id = 'p-rec-deep' AND exchange_id = 'binance';",
                "INITIAL_BALANCE_MISMATCH",
            ),
        ],
    )
    def test_recovery_rejects_deep_corruption(
        self, tmp_path: Path, corrupt_sql: str, expected_match: str
    ) -> None:
        safe_name = expected_match.replace("|", "_")
        db_path = tmp_path / f"corrupt_{safe_name}.db"
        ts = _now()
        self._seed_executed_db(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                tx.execute(corrupt_sql)
            svc = PersistenceService(db)
            with pytest.raises(RecoveryError, match=expected_match):
                svc.load_portfolio("p-rec-deep")

    def test_stale_concurrent_candidate_rejected_by_optimistic_concurrency_control(
        self, tmp_path: Path
    ) -> None:
        from app.database import ConcurrencyConflictError

        db_path = tmp_path / "occ.db"
        ts = _now()
        with DatabaseConnection(db_path) as db1, DatabaseConnection(db_path) as db2:
            svc1 = PersistenceService(db1)
            svc2 = PersistenceService(db2)
            svc1.initialize()

            live1 = PortfolioLedger(
                "p-occ",
                {"binance": {"USDT": Decimal("2000")}, "kraken": {"BTC": Decimal("0.05")}},
                created_at=ts,
            )
            svc1.save_initial_portfolio(live1)

            # Both processes/connections load the same base version (entry_seq == initial)
            live2 = svc2.load_portfolio("p-occ")
            assert live2.export_internal_state()["entry_seq"] == live1.export_internal_state()["entry_seq"]

            # Process 1 commits exec-occ-1 (advances DB entry_seq)
            exec1, _state1, replayed1 = svc1.execute_and_persist(
                config=_cfg(),
                request=PaperExecutionRequest(
                    opportunity_id="opp-occ-1",
                    risk_decision=_cross_eval(ts),
                    requested_at=ts,
                ),
                live_ledger=live1,
                order_books=_books(ts),
                execution_id="exec-occ-1",
                executed_at=ts,
                fee_schedule=_fees(),
            )
            assert exec1.status == "completed"
            assert replayed1 is False
            state_after_1 = live1.export_internal_state()

            # Process 2 tries to commit exec-occ-2 built on stale live2 -> MUST fail with OCC conflict
            stale_before = live2.export_internal_state()
            with pytest.raises(ConcurrencyConflictError, match="CONCURRENCY_CONFLICT"):
                svc2.execute_and_persist(
                    config=_cfg(),
                    request=PaperExecutionRequest(
                        opportunity_id="opp-occ-2",
                        risk_decision=_cross_eval(ts),
                        requested_at=ts,
                    ),
                    live_ledger=live2,
                    order_books=_books(ts),
                    execution_id="exec-occ-2",
                    executed_at=ts,
                    fee_schedule=_fees(),
                )

            # Stale live2 unchanged, DB unchanged (still only exec-occ-1), recovers cleanly
            assert live2.export_internal_state() == stale_before
            assert len(svc1.list_executions("p-occ")) == 1
            recovered = svc1.load_portfolio("p-occ")
            assert recovered.export_internal_state()["balances"] == state_after_1["balances"]
            assert recovered.export_internal_state()["entry_seq"] == state_after_1["entry_seq"]
            assert recovered.reconcile(checked_at=ts).is_reconciled is True


class TestMilestone632RecoveryIntegrity:
    """Regression tests for Milestone 6.3.2 independent recovery integrity validation."""

    def _seed_portfolio(self, db_path: Path, ts: datetime) -> str:
        pid = "p-rec-632"
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            svc.initialize()
            ledger = PortfolioLedger(
                pid,
                {"binance": {"USDT": Decimal("2000")}, "kraken": {"BTC": Decimal("0.05")}},
                created_at=ts,
            )
            svc.save_initial_portfolio(ledger)
            svc.execute_and_persist(
                config=_cfg(),
                request=PaperExecutionRequest(
                    opportunity_id="opp-632-1",
                    risk_decision=_cross_eval(ts),
                    requested_at=ts,
                ),
                live_ledger=ledger,
                order_books=_books(ts),
                execution_id="exec-632-1",
                executed_at=ts,
                fee_schedule=_fees(),
            )
        return pid

    def test_rejects_proportional_position_quantity_and_cost_basis_corruption(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "prop_corrupt.db"
        ts = _now()
        pid = self._seed_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                row = tx.execute(
                    "SELECT quantity, cost_basis FROM portfolio_positions "
                    "WHERE portfolio_id = ? AND exchange_id = 'binance';",
                    (pid,),
                ).fetchone()
                new_qty = str(Decimal(row["quantity"]) * Decimal("2"))
                new_cost = str(Decimal(row["cost_basis"]) * Decimal("2"))
                tx.execute(
                    "UPDATE portfolio_positions SET quantity = ?, cost_basis = ? "
                    "WHERE portfolio_id = ? AND exchange_id = 'binance';",
                    (new_qty, new_cost, pid),
                )
            with pytest.raises(RecoveryError, match="POSITION_RECONSTRUCTION_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

    def test_rejects_corrupted_gross_acquired_and_buy_fees(self, tmp_path: Path) -> None:
        db_path = tmp_path / "buy_fee_corrupt.db"
        ts = _now()
        pid = self._seed_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE portfolio_positions SET gross_quantity_acquired = '999' "
                    "WHERE portfolio_id = ? AND exchange_id = 'binance';",
                    (pid,),
                )
            with pytest.raises(RecoveryError, match="POSITION_RECONSTRUCTION_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

        db_path2 = tmp_path / "buy_fee_corrupt2.db"
        pid2 = self._seed_portfolio(db_path2, ts)
        with DatabaseConnection(db_path2) as db:
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE portfolio_positions SET total_buy_fees_base = '0.5' "
                    "WHERE portfolio_id = ? AND exchange_id = 'binance';",
                    (pid2,),
                )
            with pytest.raises(RecoveryError, match="POSITION_RECONSTRUCTION_MISMATCH"):
                PersistenceService(db).load_portfolio(pid2)

    def test_rejects_corrupted_untracked_sold_quantity(self, tmp_path: Path) -> None:
        db_path = tmp_path / "untracked_corrupt.db"
        ts = _now()
        pid = self._seed_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE portfolio_positions SET untracked_sold_quantity = '123' "
                    "WHERE portfolio_id = ? AND exchange_id = 'kraken';",
                    (pid,),
                )
            with pytest.raises(RecoveryError, match="POSITION_RECONSTRUCTION_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

    def test_rejects_corrupted_realized_pnl_alone(self, tmp_path: Path) -> None:
        db_path = tmp_path / "rpnl_corrupt.db"
        ts = _now()
        pid = self._seed_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE portfolio_positions SET realized_pnl = '42' "
                    "WHERE portfolio_id = ? AND exchange_id = 'binance';",
                    (pid,),
                )
            with pytest.raises(RecoveryError, match="POSITION_RECONSTRUCTION_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

    def test_rejects_persisted_fill_missing_settled_record(self, tmp_path: Path) -> None:
        db_path = tmp_path / "unsettled_fill.db"
        ts = _now()
        pid = self._seed_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                order_row = tx.execute(
                    "SELECT order_id, execution_id FROM orders WHERE portfolio_id = ? LIMIT 1;",
                    (pid,),
                ).fetchone()
                tx.execute(
                    """
                    INSERT INTO fills (
                        portfolio_id, fill_id, order_id, execution_id,
                        exchange_id, symbol, side, filled_quantity, fill_price,
                        fee_amount, fee_currency, filled_at
                    ) VALUES (?, 'unsettled-fill-x', ?, ?, 'binance', 'BTC/USDT', 'buy',
                              '0.001', '60000', '0.000001', 'BTC', ?);
                    """,
                    (pid, order_row["order_id"], order_row["execution_id"], datetime_to_utc_text(ts)),
                )
            with pytest.raises(RecoveryError, match="SETTLED_FILL_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

    def test_rejects_fill_missing_required_ledger_accounting_entries(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "missing_fill_entry.db"
        ts = _now()
        pid = self._seed_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                # Delete one trade_debit entry and re-number remaining seq_index + entry_seq
                # so the sequence check passes and FILL_LEDGER_MISMATCH is explicitly hit.
                target = tx.execute(
                    "SELECT entry_id FROM ledger_entries WHERE portfolio_id = ? AND entry_type = 'trade_debit' LIMIT 1;",
                    (pid,),
                ).fetchone()
                tx.execute("DELETE FROM ledger_entries WHERE entry_id = ?;", (target["entry_id"],))
                remaining = tx.execute(
                    "SELECT entry_id FROM ledger_entries WHERE portfolio_id = ? ORDER BY seq_index ASC;",
                    (pid,),
                ).fetchall()
                for idx, r in enumerate(remaining):
                    tx.execute(
                        "UPDATE ledger_entries SET entry_id = ?, seq_index = ? WHERE entry_id = ?;",
                        (f"{pid}-entry-{idx + 1}", idx, r["entry_id"]),
                    )
                tx.execute(
                    "UPDATE portfolios SET entry_seq = ? WHERE portfolio_id = ?;",
                    (len(remaining), pid),
                )
            with pytest.raises(RecoveryError, match="FILL_LEDGER_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

    def test_rejects_deleted_ledger_entry_with_unchanged_entry_seq(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "deleted_entry.db"
        ts = _now()
        pid = self._seed_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                last_row = tx.execute(
                    "SELECT entry_id FROM ledger_entries WHERE portfolio_id = ? ORDER BY seq_index DESC LIMIT 1;",
                    (pid,),
                ).fetchone()
                tx.execute("DELETE FROM ledger_entries WHERE entry_id = ?;", (last_row["entry_id"],))
            with pytest.raises(RecoveryError, match="INVALID_ENTRY_SEQUENCE"):
                PersistenceService(db).load_portfolio(pid)

    def test_rejects_seq_index_gap_and_duplicate(self, tmp_path: Path) -> None:
        db_path_gap = tmp_path / "seq_gap.db"
        ts = _now()
        pid = self._seed_portfolio(db_path_gap, ts)
        with DatabaseConnection(db_path_gap) as db:
            with db.transaction() as tx:
                last_row = tx.execute(
                    "SELECT entry_id, seq_index FROM ledger_entries WHERE portfolio_id = ? ORDER BY seq_index DESC LIMIT 1;",
                    (pid,),
                ).fetchone()
                tx.execute(
                    "UPDATE ledger_entries SET seq_index = ? WHERE entry_id = ?;",
                    (int(last_row["seq_index"]) + 2, last_row["entry_id"]),
                )
            with pytest.raises(RecoveryError, match="INVALID_ENTRY_SEQUENCE"):
                PersistenceService(db).load_portfolio(pid)

        db_path_dup = tmp_path / "seq_dup.db"
        pid2 = self._seed_portfolio(db_path_dup, ts)
        with DatabaseConnection(db_path_dup) as db:
            with db.transaction() as tx:
                rows = tx.execute(
                    "SELECT entry_id, seq_index FROM ledger_entries WHERE portfolio_id = ? ORDER BY seq_index ASC LIMIT 2;",
                    (pid2,),
                ).fetchall()
                tx.execute(
                    "UPDATE ledger_entries SET seq_index = ? WHERE entry_id = ?;",
                    (int(rows[0]["seq_index"]), rows[1]["entry_id"]),
                )
            with pytest.raises(RecoveryError, match="INVALID_ENTRY_SEQUENCE"):
                PersistenceService(db).load_portfolio(pid2)


class TestMilestone633LedgerAccounting:
    """Regression tests for Milestone 6.3.3 exact per-fill ledger accounting and entry-ID continuity."""

    def _seed_roundtrip_portfolio(self, db_path: Path, ts: datetime) -> str:
        """Seed a portfolio with a buy + tracked sell so realized_pnl_adjustment exists."""
        from app.risk.models import RiskAssessment
        from app.trading.models import PaperExecution, PaperFill

        pid = "p-rec-633"
        with DatabaseConnection(db_path) as db:
            svc = PersistenceService(db)
            svc.initialize()
            ledger = PortfolioLedger(
                pid,
                {"binance": {"USDT": Decimal("5000")}},
                created_at=ts,
            )
            svc.save_initial_portfolio(ledger)

            assessment = RiskAssessment(
                approved=True,
                risk_status="approved",
                rejection_reasons=(),
                currency="USDT",
                evaluated_notional=Decimal("600"),
                evaluated_net_profit=Decimal("10"),
                evaluated_net_return_percent=Decimal("1.6"),
                evaluation_timestamp=ts,
            )
            # Execution 1: Buy 0.01 BTC @ 60000, fee 0.00001 BTC -> net 0.00999 BTC
            cand1 = ledger.clone()
            e1 = PaperExecution(
                execution_id="exec-633-buy",
                opportunity_id="opp-633-buy",
                risk_assessment=assessment,
                orders=(
                    PaperOrder(
                        order_id="ord-633-buy",
                        opportunity_id="opp-633-buy",
                        exchange_id="binance",
                        symbol="BTC/USDT",
                        side="buy",
                        order_type="market",
                        requested_quantity=Decimal("0.01"),
                        status="filled",
                        created_at=ts,
                        updated_at=ts,
                    ),
                ),
                fills=(
                    PaperFill(
                        fill_id="fill-633-buy",
                        order_id="ord-633-buy",
                        exchange_id="binance",
                        symbol="BTC/USDT",
                        side="buy",
                        filled_quantity=Decimal("0.01"),
                        fill_price=Decimal("60000"),
                        fee_amount=Decimal("0.00001"),
                        fee_currency="BTC",
                        filled_at=ts,
                    ),
                ),
                status="completed",
                started_at=ts,
                completed_at=ts,
            )
            cand1.settle_execution(e1, timestamp=ts)
            svc.persist_execution_with_candidate(
                live_ledger=ledger, candidate_ledger=cand1, execution=e1
            )

            # Execution 2: Sell 0.00999 BTC @ 62000, fee 1.23876 USDT (produces realized_pnl_adjustment)
            cand2 = ledger.clone()
            e2 = PaperExecution(
                execution_id="exec-633-sell",
                opportunity_id="opp-633-sell",
                risk_assessment=assessment,
                orders=(
                    PaperOrder(
                        order_id="ord-633-sell",
                        opportunity_id="opp-633-sell",
                        exchange_id="binance",
                        symbol="BTC/USDT",
                        side="sell",
                        order_type="market",
                        requested_quantity=Decimal("0.00999"),
                        status="filled",
                        created_at=ts,
                        updated_at=ts,
                    ),
                ),
                fills=(
                    PaperFill(
                        fill_id="fill-633-sell",
                        order_id="ord-633-sell",
                        exchange_id="binance",
                        symbol="BTC/USDT",
                        side="sell",
                        filled_quantity=Decimal("0.00999"),
                        fill_price=Decimal("62000"),
                        fee_amount=Decimal("1.23876"),
                        fee_currency="USDT",
                        filled_at=ts,
                    ),
                ),
                status="completed",
                started_at=ts,
                completed_at=ts,
            )
            cand2.settle_execution(e2, timestamp=ts)
            svc.persist_execution_with_candidate(
                live_ledger=ledger, candidate_ledger=cand2, execution=e2
            )
        return pid

    def test_rejects_trade_debit_corruption_even_with_compensating_entry(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "comp_debit.db"
        ts = _now()
        pid = self._seed_roundtrip_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                # Corrupt buy trade_debit from -600 to -500 and add compensating -100 trade_debit
                # on the same currency so aggregate balance still reconciles!
                target = tx.execute(
                    "SELECT * FROM ledger_entries WHERE portfolio_id = ? AND fill_id = 'fill-633-buy' AND entry_type = 'trade_debit';",
                    (pid,),
                ).fetchone()
                tx.execute(
                    "UPDATE ledger_entries SET amount = '-500' WHERE entry_id = ?;",
                    (target["entry_id"],),
                )
                cnt = tx.execute(
                    "SELECT COUNT(*) AS c FROM ledger_entries WHERE portfolio_id = ?;",
                    (pid,),
                ).fetchone()["c"]
                tx.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, portfolio_id, seq_index, execution_id, order_id,
                        fill_id, exchange_id, currency, entry_type, amount,
                        timestamp, description
                    ) VALUES (?, ?, ?, NULL, NULL, NULL, 'binance', 'USDT',
                              'trade_debit', '-100', ?, 'compensating corruption');
                    """,
                    (f"{pid}-entry-{cnt + 1}", pid, cnt, datetime_to_utc_text(ts)),
                )
                tx.execute(
                    "UPDATE portfolios SET entry_seq = ? WHERE portfolio_id = ?;",
                    (cnt + 1, pid),
                )
            with pytest.raises(RecoveryError, match="FILL_LEDGER_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

    @pytest.mark.parametrize(
        "sql_template",
        [
            # 2. Change trade_credit amount
            "UPDATE ledger_entries SET amount = '999' WHERE portfolio_id = '{pid}' AND fill_id = 'fill-633-buy' AND entry_type = 'trade_credit';",
            # 3. Change fee entry amount
            "UPDATE ledger_entries SET amount = '-0.5' WHERE portfolio_id = '{pid}' AND fill_id = 'fill-633-buy' AND entry_type = 'fee';",
            # 4a. Change entry currency
            "UPDATE ledger_entries SET currency = 'ETH' WHERE portfolio_id = '{pid}' AND fill_id = 'fill-633-buy' AND entry_type = 'fee';",
            # 4b. Change entry exchange_id
            "UPDATE ledger_entries SET exchange_id = 'kraken' WHERE portfolio_id = '{pid}' AND fill_id = 'fill-633-buy' AND entry_type = 'fee';",
            # 5a. Change entry order_id
            "UPDATE ledger_entries SET order_id = 'wrong-order' WHERE portfolio_id = '{pid}' AND fill_id = 'fill-633-buy' AND entry_type = 'trade_debit';",
            # 5b. Change entry execution_id
            "UPDATE ledger_entries SET execution_id = 'wrong-exec' WHERE portfolio_id = '{pid}' AND fill_id = 'fill-633-buy' AND entry_type = 'trade_debit';",
            # 7. Corrupt realized_pnl_adjustment entry
            "UPDATE ledger_entries SET amount = '9999' WHERE portfolio_id = '{pid}' AND fill_id = 'fill-633-sell' AND entry_type = 'realized_pnl_adjustment';",
        ],
    )
    def test_rejects_corrupted_per_fill_ledger_fields(
        self, tmp_path: Path, sql_template: str
    ) -> None:
        db_path = tmp_path / "field_corrupt.db"
        ts = _now()
        pid = self._seed_roundtrip_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                tx.execute(sql_template.format(pid=pid))
            with pytest.raises(RecoveryError, match="FILL_LEDGER_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

    def test_rejects_duplicate_unexpected_per_fill_ledger_entry(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "dup_fill_entry.db"
        ts = _now()
        pid = self._seed_roundtrip_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                cnt = tx.execute(
                    "SELECT COUNT(*) AS c FROM ledger_entries WHERE portfolio_id = ?;",
                    (pid,),
                ).fetchone()["c"]
                tx.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, portfolio_id, seq_index, execution_id, order_id,
                        fill_id, exchange_id, currency, entry_type, amount,
                        timestamp, description
                    ) VALUES (?, ?, ?, 'exec-633-buy', 'ord-633-buy', 'fill-633-buy',
                              'binance', 'BTC', 'fee', '-0.00001', ?, 'duplicate fee');
                    """,
                    (f"{pid}-entry-{cnt + 1}", pid, cnt, datetime_to_utc_text(ts)),
                )
                tx.execute(
                    "UPDATE portfolios SET entry_seq = ? WHERE portfolio_id = ?;",
                    (cnt + 1, pid),
                )
            with pytest.raises(RecoveryError, match="FILL_LEDGER_MISMATCH"):
                PersistenceService(db).load_portfolio(pid)

    def test_rejects_arbitrary_nonstandard_entry_id(self, tmp_path: Path) -> None:
        db_path = tmp_path / "bad_eid.db"
        ts = _now()
        pid = self._seed_roundtrip_portfolio(db_path, ts)
        with DatabaseConnection(db_path) as db:
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE ledger_entries SET entry_id = 'arbitrary-nonstandard-id' "
                    "WHERE portfolio_id = ? AND seq_index = 0;",
                    (pid,),
                )
            with pytest.raises(RecoveryError, match="INVALID_ENTRY_SEQUENCE"):
                PersistenceService(db).load_portfolio(pid)



