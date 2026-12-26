"""Recovery-integrated offline paper-trading session (Milestones 6.4–6.4.1).

Connects ``PaperTradingEngine``, ``PortfolioLedger``, and ``PersistenceService``
with factory-controlled construction, atomic read-snapshot recovery, and strict
lifecycle:

    Created -> Risk Approved -> Executed -> Settled -> Persisted

Safety guarantees:
- Direct construction of ``PersistentPaperTradingSession(...)`` is rejected;
  usable sessions can only be created via ``start_new()`` or ``recover()``.
- No unrestricted mutable ``PortfolioLedger`` reference is exposed publicly.
- ``recover()`` loads both the ledger and execution history from one consistent,
  read-only SQLite snapshot and runs all Milestone 6.3.1–6.3.3 integrity checks.
- ``execute_approved()`` delegates atomically to ``PersistenceService.execute_and_persist``:
  in-memory portfolio state and execution history advance ONLY after SQLite
  ``COMMIT`` succeeds.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from app.data.models import OrderBookSnapshot
from app.database.persistence_service import PersistenceService
from app.risk.fees import FeeSchedule
from app.trading.config import PaperTradingConfig
from app.trading.engine import OrderBookInput, PaperExecutionRequest
from app.trading.exceptions import InvalidExecutionRequestError, PaperTradingDisabledError
from app.trading.models import PaperExecution, PaperOrder
from app.trading.portfolio import (
    PortfolioLedger,
    PortfolioLedgerEntry,
    PortfolioReconciliationReport,
    PortfolioState,
    PortfolioSummary,
)

ExecutionLifecycleStage = Literal[
    "created",
    "risk_approved",
    "executed",
    "settled",
    "persisted",
]

# Private sentinel enforcing that sessions are constructed only via start_new() or recover().
_SESSION_FACTORY_TOKEN = object()


class PersistedExecutionResult(BaseModel):
    """Immutable outcome of a lifecycle-complete persisted paper execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    execution: PaperExecution
    portfolio_state: PortfolioState
    lifecycle_stage: ExecutionLifecycleStage
    replayed: bool = False


class PersistentPaperTradingSession:
    """Deterministic, restart-safe offline paper-trading session.

    Must be constructed exclusively via :meth:`start_new` or :meth:`recover`.
    """

    def __init__(
        self,
        *,
        config: PaperTradingConfig,
        persistence: PersistenceService,
        portfolio_ledger: PortfolioLedger,
        execution_history: Sequence[PaperExecution] = (),
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate: Decimal | None = None,
        fixed_adverse_slippage_percent: Decimal | None = None,
        _factory_token: object | None = None,
    ) -> None:
        if _factory_token is not _SESSION_FACTORY_TOKEN:
            raise InvalidExecutionRequestError(
                "PersistentPaperTradingSession cannot be constructed directly; "
                "use PersistentPaperTradingSession.start_new() or "
                "PersistentPaperTradingSession.recover()."
            )
        if not isinstance(config, PaperTradingConfig):
            raise InvalidExecutionRequestError(
                f"config must be a PaperTradingConfig instance, got {type(config).__name__}."
            )
        if not config.enabled:
            raise PaperTradingDisabledError(
                "Paper trading is disabled. Set PaperTradingConfig(enabled=True, "
                "starting_balance=...) explicitly to start or recover a session."
            )
        if not isinstance(persistence, PersistenceService):
            raise InvalidExecutionRequestError(
                f"persistence must be a PersistenceService instance, got {type(persistence).__name__}."
            )
        if not isinstance(portfolio_ledger, PortfolioLedger):
            raise InvalidExecutionRequestError(
                f"portfolio_ledger must be a PortfolioLedger instance, got {type(portfolio_ledger).__name__}."
            )

        self._config = config
        self._persistence = persistence
        self._portfolio_ledger = portfolio_ledger
        self._execution_history: list[PaperExecution] = list(execution_history)
        self._fee_schedule = fee_schedule
        self._fixed_fee_rate = fixed_fee_rate
        self._fixed_adverse_slippage_percent = fixed_adverse_slippage_percent

    @classmethod
    def start_new(
        cls,
        *,
        config: PaperTradingConfig,
        persistence: PersistenceService,
        portfolio_id: str,
        initial_balances: Mapping[str, Mapping[str, object]],
        created_at: datetime | None = None,
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate: Decimal | None = None,
        fixed_adverse_slippage_percent: Decimal | None = None,
    ) -> "PersistentPaperTradingSession":
        """Initialize the database and persist a brand-new portfolio.

        Fails explicitly if ``portfolio_id`` already exists (never overwrites).
        """
        if not isinstance(config, PaperTradingConfig) or not config.enabled:
            raise PaperTradingDisabledError(
                "Paper trading must be explicitly enabled before starting a new session."
            )
        persistence.initialize()
        ledger = PortfolioLedger(
            portfolio_id,
            initial_balances,
            created_at=created_at,
        )
        persistence.save_initial_portfolio(ledger)
        return cls(
            config=config,
            persistence=persistence,
            portfolio_ledger=ledger,
            execution_history=(),
            fee_schedule=fee_schedule,
            fixed_fee_rate=fixed_fee_rate,
            fixed_adverse_slippage_percent=fixed_adverse_slippage_percent,
            _factory_token=_SESSION_FACTORY_TOKEN,
        )

    @classmethod
    def recover(
        cls,
        *,
        config: PaperTradingConfig,
        persistence: PersistenceService,
        portfolio_id: str,
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate: Decimal | None = None,
        fixed_adverse_slippage_percent: Decimal | None = None,
    ) -> "PersistentPaperTradingSession":
        """Initialize the database and recover portfolio + history in one read snapshot.

        Never creates a new portfolio on missing or corrupted state, never uses
        a write transaction for recovery reads, and never modifies financial records.
        """
        if not isinstance(config, PaperTradingConfig) or not config.enabled:
            raise PaperTradingDisabledError(
                "Paper trading must be explicitly enabled before recovering a session."
            )
        persistence.initialize()
        ledger, history = persistence.load_portfolio_snapshot(portfolio_id)
        return cls(
            config=config,
            persistence=persistence,
            portfolio_ledger=ledger,
            execution_history=history,
            fee_schedule=fee_schedule,
            fixed_fee_rate=fixed_fee_rate,
            fixed_adverse_slippage_percent=fixed_adverse_slippage_percent,
            _factory_token=_SESSION_FACTORY_TOKEN,
        )

    @property
    def config(self) -> PaperTradingConfig:
        return self._config

    @property
    def persistence(self) -> PersistenceService:
        return self._persistence

    @property
    def portfolio_id(self) -> str:
        return self._portfolio_ledger.portfolio_id

    @property
    def entries(self) -> tuple[PortfolioLedgerEntry, ...]:
        """Immutable tuple copy of the portfolio's ledger entries."""
        return self._portfolio_ledger.entries

    @property
    def execution_history(self) -> tuple[PaperExecution, ...]:
        """Immutable tuple copy of persisted executions."""
        return tuple(self._execution_history)

    def export_state(self) -> dict[str, object]:
        """Return an isolated deep copy of the internal portfolio ledger state."""
        return self._portfolio_ledger.export_internal_state()

    def execute_approved(
        self,
        request: PaperExecutionRequest,
        *,
        order_books: OrderBookInput,
        orders: Sequence[PaperOrder] | None = None,
        execution_id: str | None = None,
        executed_at: datetime | None = None,
    ) -> PersistedExecutionResult:
        """Execute, settle, reconcile, and persist an approved opportunity atomically.

        Lifecycle: Created -> Risk Approved -> Executed -> Settled -> Persisted.
        In-memory portfolio state and execution history are updated ONLY after
        SQLite ``COMMIT`` succeeds.
        """
        persisted_exec, state, replayed = self._persistence.execute_and_persist(
            config=self._config,
            request=request,
            live_ledger=self._portfolio_ledger,
            order_books=order_books,
            orders=orders,
            execution_id=execution_id,
            executed_at=executed_at,
            fee_schedule=self._fee_schedule,
            fixed_fee_rate=self._fixed_fee_rate,
            fixed_adverse_slippage_percent=self._fixed_adverse_slippage_percent,
        )
        if not replayed:
            self._execution_history.append(persisted_exec)
        return PersistedExecutionResult(
            execution=persisted_exec,
            portfolio_state=state,
            lifecycle_stage="persisted",
            replayed=replayed,
        )

    def snapshot(
        self,
        *,
        valuation_books: Sequence[OrderBookSnapshot] | None = None,
        now: datetime | None = None,
    ) -> PortfolioState:
        return self._portfolio_ledger.snapshot(
            valuation_books=valuation_books,
            max_age_seconds=self._config.max_order_book_age_seconds,
            now=now,
        )

    def summarize(
        self,
        *,
        valuation_books: Sequence[OrderBookSnapshot] | None = None,
        now: datetime | None = None,
    ) -> PortfolioSummary:
        return self._portfolio_ledger.summarize(
            valuation_books=valuation_books,
            max_age_seconds=self._config.max_order_book_age_seconds,
            now=now,
        )

    def reconcile(self, *, checked_at: datetime | None = None) -> PortfolioReconciliationReport:
        return self._portfolio_ledger.reconcile(checked_at=checked_at)
