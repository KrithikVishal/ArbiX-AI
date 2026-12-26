"""Atomic prepare/validate/commit/publish persistence and restart recovery service."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Sequence

from app.database.connection import (
    ConcurrencyConflictError,
    DatabaseConnection,
    IdempotencyConflictError,
    PersistenceError,
    RecoveryError,
)
from app.database.migrations import run_migrations
from app.database.repositories.execution_repository import (
    ExecutionRepository,
    compute_execution_payload_digest,
)
from app.database.repositories.ledger_repository import LedgerRepository
from app.database.repositories.portfolio_repository import PortfolioRepository
from app.trading.config import PaperTradingConfig
from app.trading.engine import OrderBookInput, PaperExecutionRequest, PaperTradingEngine
from app.trading.exceptions import ExecutionValidationError
from app.trading.models import PaperExecution, PaperOrder
from app.trading.portfolio import PortfolioLedger, PortfolioState
from app.risk.fees import FeeSchedule


class PersistenceService:
    """Coordinates durable SQLite persistence, idempotency, concurrency control, and recovery."""

    def __init__(
        self,
        db: DatabaseConnection,
        *,
        execution_repo: ExecutionRepository | None = None,
        portfolio_repo: PortfolioRepository | None = None,
        ledger_repo: LedgerRepository | None = None,
    ) -> None:
        self._db = db
        self._execution_repo = execution_repo or ExecutionRepository()
        self._portfolio_repo = portfolio_repo or PortfolioRepository()
        self._ledger_repo = ledger_repo or LedgerRepository()
        self._locks_guard = threading.Lock()
        self._portfolio_locks: dict[str, threading.Lock] = {}

    def _get_portfolio_lock(self, portfolio_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._portfolio_locks.get(portfolio_id)
            if lock is None:
                lock = threading.Lock()
                self._portfolio_locks[portfolio_id] = lock
            return lock

    @property
    def db(self) -> DatabaseConnection:
        return self._db

    def initialize(self) -> list[int]:
        """Run ordered transactional schema migrations."""
        return run_migrations(self._db)

    def save_initial_portfolio(self, ledger: PortfolioLedger) -> None:
        """Persist a newly created portfolio and its initial ledger entries atomically."""
        state = ledger.export_internal_state()
        portfolio_id = str(state["portfolio_id"])
        report = ledger.reconcile(checked_at=state["updated_at"])  # type: ignore[arg-type]
        if not report.is_reconciled:
            raise PersistenceError(
                f"Cannot persist unreconciled portfolio '{portfolio_id}': {'; '.join(report.issues)}"
            )

        with self._get_portfolio_lock(portfolio_id):
            with self._db.transaction() as tx:
                if self._portfolio_repo.portfolio_exists(tx, portfolio_id):
                    raise PersistenceError(
                        f"Portfolio '{portfolio_id}' already exists in database."
                    )
                self._portfolio_repo.upsert_portfolio_metadata(
                    tx,
                    portfolio_id=portfolio_id,
                    created_at=state["created_at"],  # type: ignore[arg-type]
                    updated_at=state["updated_at"],  # type: ignore[arg-type]
                    entry_seq=int(state["entry_seq"]),  # type: ignore[arg-type]
                )
                self._portfolio_repo.insert_initial_balances(
                    tx,
                    portfolio_id,
                    state["initial_balances"],  # type: ignore[arg-type]
                )
                self._portfolio_repo.replace_balances(
                    tx,
                    portfolio_id,
                    state["balances"],  # type: ignore[arg-type]
                )
                self._portfolio_repo.replace_positions(
                    tx,
                    portfolio_id,
                    state["positions"],  # type: ignore[arg-type]
                )
                self._portfolio_repo.replace_reservations(
                    tx,
                    portfolio_id,
                    state["reservations"],  # type: ignore[arg-type]
                )
                self._portfolio_repo.insert_settled_fills(
                    tx,
                    portfolio_id,
                    state["settled_fill_ids"],  # type: ignore[arg-type]
                )
                self._ledger_repo.insert_entries(
                    tx,
                    portfolio_id,
                    state["entries"],  # type: ignore[arg-type]
                    start_seq_index=0,
                )

    def persist_execution_with_candidate(
        self,
        *,
        live_ledger: PortfolioLedger,
        candidate_ledger: PortfolioLedger,
        execution: PaperExecution,
    ) -> tuple[PaperExecution, bool]:
        """Atomically persist ``execution`` and ``candidate_ledger``, then publish to ``live_ledger``.

        Enforces both per-portfolio locking and optimistic concurrency control
        (``db.entry_seq == prior_state.entry_seq``) so stale candidates can never
        overwrite newer committed state.
        """
        portfolio_id = live_ledger.portfolio_id
        with self._get_portfolio_lock(portfolio_id):
            return self._persist_execution_with_candidate_locked(
                live_ledger=live_ledger,
                candidate_ledger=candidate_ledger,
                execution=execution,
            )

    def _persist_execution_with_candidate_locked(
        self,
        *,
        live_ledger: PortfolioLedger,
        candidate_ledger: PortfolioLedger,
        execution: PaperExecution,
    ) -> tuple[PaperExecution, bool]:
        prior_state = live_ledger.export_internal_state()
        cand_state = candidate_ledger.export_internal_state()
        portfolio_id = str(prior_state["portfolio_id"])
        expected_entry_seq = int(prior_state["entry_seq"])  # type: ignore[arg-type]
        if str(cand_state["portfolio_id"]) != portfolio_id:
            raise PersistenceError(
                f"Portfolio ID mismatch: live='{portfolio_id}', candidate='{cand_state['portfolio_id']}'."
            )

        # Validate candidate portfolio reconciliation before touching SQLite
        report = candidate_ledger.reconcile(checked_at=cand_state["updated_at"])  # type: ignore[arg-type]
        if not report.is_reconciled:
            raise PersistenceError(
                f"Candidate portfolio failed reconciliation before commit: {'; '.join(report.issues)}"
            )

        digest = compute_execution_payload_digest(execution)
        prior_entries = prior_state["entries"]  # type: ignore[assignment]
        cand_entries = cand_state["entries"]  # type: ignore[assignment]
        new_entries = cand_entries[len(prior_entries) :]  # type: ignore[index]
        prior_settled = prior_state["settled_fill_ids"]  # type: ignore[assignment]
        cand_settled = cand_state["settled_fill_ids"]  # type: ignore[assignment]
        new_settled = cand_settled - prior_settled  # type: ignore[operator]

        replayed = False
        result_execution = execution

        with self._db.transaction() as tx:
            meta_row = tx.execute(
                "SELECT entry_seq FROM portfolios WHERE portfolio_id = ?;",
                (portfolio_id,),
            ).fetchone()
            if meta_row is None:
                raise PersistenceError(
                    f"Portfolio '{portfolio_id}' does not exist; call save_initial_portfolio() first."
                )

            existing_digest = self._execution_repo.get_payload_digest(
                tx, portfolio_id, execution.execution_id
            )
            if existing_digest is not None:
                if existing_digest != digest:
                    raise IdempotencyConflictError(
                        f"IDEMPOTENCY_CONFLICT: execution_id '{execution.execution_id}' "
                        f"already exists in portfolio '{portfolio_id}' with a different payload."
                    )
                existing_exec = self._execution_repo.get_execution(
                    tx, portfolio_id, execution.execution_id
                )
                assert existing_exec is not None
                result_execution = existing_exec
                replayed = True
            else:
                db_entry_seq = int(meta_row["entry_seq"])
                if db_entry_seq != expected_entry_seq:
                    raise ConcurrencyConflictError(
                        f"CONCURRENCY_CONFLICT: portfolio '{portfolio_id}' advanced in database "
                        f"(expected entry_seq={expected_entry_seq}, db entry_seq={db_entry_seq})."
                    )
                self._execution_repo.insert_execution(
                    tx,
                    portfolio_id,
                    execution,
                    payload_digest=digest,
                )
                if new_entries:
                    self._ledger_repo.insert_entries(
                        tx,
                        portfolio_id,
                        new_entries,
                        start_seq_index=len(prior_entries),  # type: ignore[arg-type]
                    )
                if new_settled:
                    self._portfolio_repo.insert_settled_fills(
                        tx,
                        portfolio_id,
                        new_settled,
                    )
                self._portfolio_repo.replace_balances(
                    tx,
                    portfolio_id,
                    cand_state["balances"],  # type: ignore[arg-type]
                )
                self._portfolio_repo.replace_positions(
                    tx,
                    portfolio_id,
                    cand_state["positions"],  # type: ignore[arg-type]
                )
                self._portfolio_repo.replace_reservations(
                    tx,
                    portfolio_id,
                    cand_state["reservations"],  # type: ignore[arg-type]
                )
                self._portfolio_repo.upsert_portfolio_metadata(
                    tx,
                    portfolio_id=portfolio_id,
                    created_at=cand_state["created_at"],  # type: ignore[arg-type]
                    updated_at=cand_state["updated_at"],  # type: ignore[arg-type]
                    entry_seq=int(cand_state["entry_seq"]),  # type: ignore[arg-type]
                )

        # DB transaction committed — publish candidate state only for new commits
        if not replayed:
            live_ledger.apply_internal_state(cand_state)

        return result_execution, replayed

    def execute_and_persist(
        self,
        *,
        config: PaperTradingConfig,
        request: PaperExecutionRequest,
        live_ledger: PortfolioLedger,
        order_books: OrderBookInput,
        orders: Sequence[PaperOrder] | None = None,
        execution_id: str | None = None,
        executed_at: datetime | None = None,
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate=None,
        fixed_adverse_slippage_percent=None,
    ) -> tuple[PaperExecution, PortfolioState, bool]:
        """Run full prepare -> validate -> SQLite commit -> publish workflow.

        Acquires the per-portfolio lock and enforces optimistic concurrency
        control so stale candidates can never overwrite newer committed state.
        """
        eff_exec_id = (
            execution_id.strip()
            if isinstance(execution_id, str) and execution_id.strip()
            else f"exec-{request.opportunity_id}"
        )
        portfolio_id = live_ledger.portfolio_id

        with self._get_portfolio_lock(portfolio_id):
            # If this execution_id is already persisted, validate payload digest
            # without re-reserving against post-execution balances.
            conn = self._db.connect()
            existing_digest = self._execution_repo.get_payload_digest(
                conn, portfolio_id, eff_exec_id
            )
            if existing_digest is not None:
                replay_engine = PaperTradingEngine(
                    config,
                    request.risk_decision,
                    market_snapshot=order_books,
                    portfolio_ledger=None,
                    fee_schedule=fee_schedule,
                    fixed_fee_rate=fixed_fee_rate,
                    fixed_adverse_slippage_percent=fixed_adverse_slippage_percent,
                )
                candidate_exec = replay_engine.execute(
                    request,
                    order_books=order_books,
                    orders=orders,
                    execution_id=eff_exec_id,
                    executed_at=executed_at,
                )
                candidate_digest = compute_execution_payload_digest(candidate_exec)
                if candidate_digest != existing_digest:
                    raise IdempotencyConflictError(
                        f"IDEMPOTENCY_CONFLICT: execution_id '{eff_exec_id}' already "
                        f"exists in portfolio '{portfolio_id}' with a different payload."
                    )
                existing_exec = self._execution_repo.get_execution(
                    conn, portfolio_id, eff_exec_id
                )
                assert existing_exec is not None
                return (
                    existing_exec,
                    live_ledger.snapshot(now=existing_exec.completed_at or existing_exec.started_at),
                    True,
                )

            candidate_ledger = live_ledger.clone()
            engine = PaperTradingEngine(
                config,
                request.risk_decision,
                market_snapshot=order_books,
                portfolio_ledger=candidate_ledger,
                fee_schedule=fee_schedule,
                fixed_fee_rate=fixed_fee_rate,
                fixed_adverse_slippage_percent=fixed_adverse_slippage_percent,
            )
            execution = engine.execute(
                request,
                order_books=order_books,
                orders=orders,
                execution_id=eff_exec_id,
                executed_at=executed_at,
            )
            persisted, replayed = self._persist_execution_with_candidate_locked(
                live_ledger=live_ledger,
                candidate_ledger=candidate_ledger,
                execution=execution,
            )
            return (
                persisted,
                live_ledger.snapshot(now=persisted.completed_at or persisted.started_at),
                replayed,
            )

    def load_portfolio(self, portfolio_id: str) -> PortfolioLedger:
        """Restore and reconcile a persisted portfolio from SQLite.

        Validates balances, positions, cost basis, active reservations, settled
        fill IDs (including cross-checking against the ``fills`` table), initial
        balances, and ledger sequence. Raises ``RecoveryError`` on any mismatch.
        """
        conn = self._db.connect()
        data = self._portfolio_repo.load_portfolio_state(conn, portfolio_id)
        if data is None:
            raise RecoveryError(f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist.")
        entries = self._ledger_repo.list_entries(conn, portfolio_id)
        settled_fill_ids: set[str] = data["settled_fill_ids"]  # type: ignore[assignment]

        # Cross-check settled_fill_ids against persisted fills table
        persisted_fill_rows = conn.execute(
            "SELECT fill_id FROM fills WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchall()
        persisted_fill_ids = {str(r["fill_id"]) for r in persisted_fill_rows}
        orphan_settled = settled_fill_ids - persisted_fill_ids
        if orphan_settled:
            raise RecoveryError(
                f"SETTLED_FILL_MISMATCH: portfolio '{portfolio_id}' lists settled fill_ids "
                f"missing from fills table: {sorted(orphan_settled)}."
            )

        # Cross-check initial_balances against initial_balance ledger entries
        initial_balances: dict[tuple[str, str], object] = data["initial_balances"]  # type: ignore[assignment]
        expected_init_nonzero = {
            k: v for k, v in initial_balances.items() if v != 0
        }
        ledger_init = {
            (e.exchange_id, e.currency): e.amount
            for e in entries
            if e.entry_type == "initial_balance"
        }
        if expected_init_nonzero != ledger_init:
            raise RecoveryError(
                f"INITIAL_BALANCE_MISMATCH: portfolio '{portfolio_id}' initial_balances "
                f"do not match initial_balance ledger entries."
            )

        try:
            return PortfolioLedger.from_persisted_state(
                portfolio_id=data["portfolio_id"],  # type: ignore[arg-type]
                created_at=data["created_at"],  # type: ignore[arg-type]
                updated_at=data["updated_at"],  # type: ignore[arg-type]
                balances=data["balances"],  # type: ignore[arg-type]
                initial_balances=data["initial_balances"],  # type: ignore[arg-type]
                positions=data["positions"],  # type: ignore[arg-type]
                reservations=data["reservations"],  # type: ignore[arg-type]
                entries=entries,
                settled_fill_ids=settled_fill_ids,
                entry_seq=int(data["entry_seq"]),  # type: ignore[arg-type]
                require_reconciliation=True,
            )
        except ExecutionValidationError as exc:
            raise RecoveryError(
                f"Failed to recover portfolio '{portfolio_id}': {exc}"
            ) from exc

    def load_execution(self, portfolio_id: str, execution_id: str) -> PaperExecution | None:
        conn = self._db.connect()
        return self._execution_repo.get_execution(conn, portfolio_id, execution_id)

    def list_executions(self, portfolio_id: str) -> list[PaperExecution]:
        conn = self._db.connect()
        return self._execution_repo.list_executions(conn, portfolio_id)
