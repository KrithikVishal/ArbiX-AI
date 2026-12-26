"""Atomic prepare/validate/commit/publish persistence and restart recovery service."""

from __future__ import annotations

import threading
from collections import Counter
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
        """Restore and independently validate a persisted portfolio from SQLite."""
        ledger, _executions = self.load_portfolio_snapshot(portfolio_id)
        return ledger

    def load_portfolio_snapshot(
        self, portfolio_id: str
    ) -> tuple[PortfolioLedger, list[PaperExecution]]:
        """Restore portfolio ledger and execution history from one consistent read snapshot.

        Uses a read-only ``BEGIN;`` snapshot (never a write transaction) so a
        concurrent writer committing between queries cannot produce a mixed
        portfolio/history result. Runs all Milestone 6.3.1–6.3.3 integrity checks
        within that snapshot. Raises ``RecoveryError`` on any discrepancy.
        """
        with self._db.read_transaction() as conn:
            return self._load_portfolio_snapshot_from_conn(conn, portfolio_id)

    def _load_portfolio_snapshot_from_conn(
        self,
        conn: object,
        portfolio_id: str,
    ) -> tuple[PortfolioLedger, list[PaperExecution]]:
        data = self._portfolio_repo.load_portfolio_state(conn, portfolio_id)  # type: ignore[arg-type]
        if data is None:
            raise RecoveryError(f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist.")
        entries = self._ledger_repo.list_entries(conn, portfolio_id)  # type: ignore[arg-type]
        settled_fill_ids: set[str] = data["settled_fill_ids"]  # type: ignore[assignment]
        persisted_entry_seq = int(data["entry_seq"])  # type: ignore[arg-type]

        # 1) Exact ledger sequence continuity (seq_index, entry_seq, entry_id suffix)
        raw_seq_rows = conn.execute(
            """
            SELECT entry_id, seq_index FROM ledger_entries
            WHERE portfolio_id = ?
            ORDER BY seq_index ASC, rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        seq_indices = [int(r["seq_index"]) for r in raw_seq_rows]
        if len(seq_indices) != len(set(seq_indices)):
            raise RecoveryError(
                f"INVALID_ENTRY_SEQUENCE: duplicate seq_index detected in ledger_entries "
                f"for portfolio '{portfolio_id}'."
            )
        expected_indices = list(range(len(raw_seq_rows)))
        if seq_indices != expected_indices:
            raise RecoveryError(
                f"INVALID_ENTRY_SEQUENCE: non-contiguous seq_index values for portfolio "
                f"'{portfolio_id}': expected {expected_indices}, got {seq_indices}."
            )
        if persisted_entry_seq != len(raw_seq_rows):
            raise RecoveryError(
                f"INVALID_ENTRY_SEQUENCE: portfolio '{portfolio_id}' entry_seq "
                f"({persisted_entry_seq}) does not match persisted ledger entry count "
                f"({len(raw_seq_rows)})."
            )
        for expected_num, row in enumerate(raw_seq_rows, start=1):
            eid = str(row["entry_id"])
            expected_eid = f"{portfolio_id}-entry-{expected_num}"
            if eid != expected_eid:
                raise RecoveryError(
                    f"INVALID_ENTRY_SEQUENCE: entry_id '{eid}' does not match expected "
                    f"'{expected_eid}' at seq_index {expected_num - 1}."
                )

        # 2) Exact bidirectional settled-fill & per-fill ledger accounting consistency
        raw_fill_rows = conn.execute(
            "SELECT fill_id, fee_amount FROM fills WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchall()
        raw_fill_ids = {str(r["fill_id"]) for r in raw_fill_rows}

        orphan_settled = settled_fill_ids - raw_fill_ids
        if orphan_settled:
            raise RecoveryError(
                f"SETTLED_FILL_MISMATCH: portfolio '{portfolio_id}' lists settled fill_ids "
                f"missing from fills table: {sorted(orphan_settled)}."
            )
        unsettled_persisted = raw_fill_ids - settled_fill_ids
        if unsettled_persisted:
            raise RecoveryError(
                f"SETTLED_FILL_MISMATCH: portfolio '{portfolio_id}' has persisted fills "
                f"missing from portfolio_settled_fills: {sorted(unsettled_persisted)}."
            )

        try:
            persisted_executions = self._execution_repo.list_executions(conn, portfolio_id)
        except Exception as exc:
            raise RecoveryError(
                f"Failed to load persisted executions for portfolio '{portfolio_id}': {exc}"
            ) from exc
        persisted_fills_by_id = {
            fill.fill_id: fill
            for execution in persisted_executions
            for fill in execution.fills
        }

        debit_counts: dict[str, int] = {}
        credit_counts: dict[str, int] = {}
        fee_counts: dict[str, int] = {}
        for entry in entries:
            if entry.fill_id is None:
                continue
            if entry.entry_type == "trade_debit":
                debit_counts[entry.fill_id] = debit_counts.get(entry.fill_id, 0) + 1
            elif entry.entry_type == "trade_credit":
                credit_counts[entry.fill_id] = credit_counts.get(entry.fill_id, 0) + 1
            elif entry.entry_type == "fee":
                fee_counts[entry.fill_id] = fee_counts.get(entry.fill_id, 0) + 1

        for fill_id, fill in sorted(persisted_fills_by_id.items()):
            if debit_counts.get(fill_id, 0) != 1:
                raise RecoveryError(
                    f"FILL_LEDGER_MISMATCH: fill '{fill_id}' expected exactly 1 trade_debit "
                    f"entry, found {debit_counts.get(fill_id, 0)}."
                )
            if credit_counts.get(fill_id, 0) != 1:
                raise RecoveryError(
                    f"FILL_LEDGER_MISMATCH: fill '{fill_id}' expected exactly 1 trade_credit "
                    f"entry, found {credit_counts.get(fill_id, 0)}."
                )
            expected_fee_entries = 1 if fill.fee_amount > 0 else 0
            if fee_counts.get(fill_id, 0) != expected_fee_entries:
                raise RecoveryError(
                    f"FILL_LEDGER_MISMATCH: fill '{fill_id}' expected {expected_fee_entries} "
                    f"fee entry(ies), found {fee_counts.get(fill_id, 0)}."
                )

        # 3) Cross-check initial_balances against initial_balance ledger entries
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

        # 4) Independently reconstruct positions by replaying persisted executions
        # through the exact same PortfolioLedger settlement convention.
        init_by_exchange: dict[str, dict[str, object]] = {}
        for (ex, ccy), amt in initial_balances.items():
            init_by_exchange.setdefault(ex, {})[ccy] = amt

        try:
            replay_ledger = PortfolioLedger(
                f"{portfolio_id}-replay",
                init_by_exchange,
                created_at=data["created_at"],  # type: ignore[arg-type]
            )
            for execution in persisted_executions:
                replay_ledger.settle_execution(
                    execution,
                    timestamp=execution.completed_at or execution.started_at,
                )
        except ExecutionValidationError as exc:
            raise RecoveryError(
                f"POSITION_RECONSTRUCTION_MISMATCH: failed to replay persisted executions "
                f"for portfolio '{portfolio_id}': {exc}"
            ) from exc

        # 4b) Exact per-fill ledger accounting validation (prevents compensating corruption)
        fill_entry_types = ("trade_debit", "trade_credit", "fee", "realized_pnl_adjustment")
        persisted_fill_entry_sig = Counter(
            (
                e.entry_type,
                e.execution_id,
                e.order_id,
                e.fill_id,
                e.exchange_id,
                e.currency,
                e.amount,
            )
            for e in entries
            if e.entry_type in fill_entry_types or e.fill_id is not None
        )
        replayed_fill_entry_sig = Counter(
            (
                e.entry_type,
                e.execution_id,
                e.order_id,
                e.fill_id,
                e.exchange_id,
                e.currency,
                e.amount,
            )
            for e in replay_ledger.entries
            if e.entry_type in fill_entry_types or e.fill_id is not None
        )
        if persisted_fill_entry_sig != replayed_fill_entry_sig:
            missing = replayed_fill_entry_sig - persisted_fill_entry_sig
            unexpected = persisted_fill_entry_sig - replayed_fill_entry_sig
            raise RecoveryError(
                f"FILL_LEDGER_MISMATCH: persisted per-fill ledger entries do not match "
                f"canonical settlement replay for portfolio '{portfolio_id}'. "
                f"missing={list(missing.elements())}, unexpected={list(unexpected.elements())}."
            )

        replayed_positions = replay_ledger.export_internal_state()["positions"]  # type: ignore[assignment]
        persisted_positions = data["positions"]  # type: ignore[assignment]
        if set(persisted_positions.keys()) != set(replayed_positions.keys()):  # type: ignore[attr-defined]
            raise RecoveryError(
                f"POSITION_RECONSTRUCTION_MISMATCH: position keys mismatch for portfolio "
                f"'{portfolio_id}': persisted={sorted(persisted_positions.keys())}, "  # type: ignore[attr-defined]
                f"reconstructed={sorted(replayed_positions.keys())}."  # type: ignore[attr-defined]
            )

        position_fields = (
            "quantity",
            "gross_quantity_acquired",
            "total_buy_fees_base",
            "total_buy_fees_quote_equivalent",
            "cost_basis",
            "average_entry_price",
            "untracked_sold_quantity",
            "realized_pnl",
        )
        for key in sorted(persisted_positions.keys()):  # type: ignore[attr-defined]
            p_pos = persisted_positions[key]  # type: ignore[index]
            r_pos = replayed_positions[key]  # type: ignore[index]
            for field_name in position_fields:
                p_val = getattr(p_pos, field_name)
                r_val = getattr(r_pos, field_name)
                if p_val != r_val:
                    raise RecoveryError(
                        f"POSITION_RECONSTRUCTION_MISMATCH: {key[0]}:{key[1]} field "
                        f"'{field_name}' persisted={p_val} != reconstructed={r_val}."
                    )

        try:
            ledger = PortfolioLedger.from_persisted_state(
                portfolio_id=data["portfolio_id"],  # type: ignore[arg-type]
                created_at=data["created_at"],  # type: ignore[arg-type]
                updated_at=data["updated_at"],  # type: ignore[arg-type]
                balances=data["balances"],  # type: ignore[arg-type]
                initial_balances=data["initial_balances"],  # type: ignore[arg-type]
                positions=data["positions"],  # type: ignore[arg-type]
                reservations=data["reservations"],  # type: ignore[arg-type]
                entries=entries,
                settled_fill_ids=settled_fill_ids,
                entry_seq=persisted_entry_seq,
                require_reconciliation=True,
            )
        except ExecutionValidationError as exc:
            raise RecoveryError(
                f"Failed to recover portfolio '{portfolio_id}': {exc}"
            ) from exc
        return ledger, persisted_executions

    def load_execution(self, portfolio_id: str, execution_id: str) -> PaperExecution | None:
        conn = self._db.connect()
        return self._execution_repo.get_execution(conn, portfolio_id, execution_id)

    def list_executions(self, portfolio_id: str) -> list[PaperExecution]:
        conn = self._db.connect()
        return self._execution_repo.list_executions(conn, portfolio_id)
