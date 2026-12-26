"""Replay execution adapter over PersistentPaperTradingSession (Milestone 10.2b).

Guarantees:
- Uses ``PersistentPaperTradingSession.start_new()`` and ``recover()`` exclusively.
- Generates deterministic ``execution_id`` values from ``replay_spec_id`` and an ordinal.
- Tracks consumed order-book depth per ``(exchange, symbol, snapshot_event_hash, side, price)``
  so separate executions sharing one snapshot generation cannot double-spend liquidity.
- Commits to isolated ``replay.db`` before advancing ordinals or recording consumption.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal

from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.database.persistence_service import PersistenceService
from app.replay.exceptions import ReplayError
from app.replay.sync import SyncDecision
from app.risk.fees import FeeSchedule
from app.risk.models import RiskContext
from app.trading.config import PaperTradingConfig
from app.trading.engine import PaperExecutionRequest
from app.trading.models import PaperExecution
from app.trading.portfolio import PortfolioState
from app.trading.session import PersistedExecutionResult, PersistentPaperTradingSession


class ReplayExecutionAdapter:
    """Bridges synchronized replay decisions to ``PersistentPaperTradingSession``."""

    def __init__(
        self,
        *,
        replay_spec_id: str,
        session: PersistentPaperTradingSession,
        next_execution_ordinal: int = 1,
    ) -> None:
        self._replay_spec_id = replay_spec_id
        self._session = session
        self._next_execution_ordinal = next_execution_ordinal
        # (exchange, symbol, snapshot_event_hash, side, price_str) -> Decimal consumed qty
        self._consumed_depth: dict[tuple[str, str, str, str, str], Decimal] = {}

    @classmethod
    def start_new(
        cls,
        *,
        replay_spec_id: str,
        config: PaperTradingConfig,
        persistence: PersistenceService,
        portfolio_id: str,
        initial_balances: Mapping[str, Mapping[str, object]],
        created_at: datetime,
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate: Decimal | None = None,
        fixed_adverse_slippage_percent: Decimal | None = None,
    ) -> "ReplayExecutionAdapter":
        session = PersistentPaperTradingSession.start_new(
            config=config,
            persistence=persistence,
            portfolio_id=portfolio_id,
            initial_balances=initial_balances,
            created_at=created_at,
            fee_schedule=fee_schedule,
            fixed_fee_rate=fixed_fee_rate,
            fixed_adverse_slippage_percent=fixed_adverse_slippage_percent,
        )
        return cls(replay_spec_id=replay_spec_id, session=session, next_execution_ordinal=1)

    @classmethod
    def recover(
        cls,
        *,
        replay_spec_id: str,
        config: PaperTradingConfig,
        persistence: PersistenceService,
        portfolio_id: str,
        next_execution_ordinal: int,
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate: Decimal | None = None,
        fixed_adverse_slippage_percent: Decimal | None = None,
    ) -> "ReplayExecutionAdapter":
        session = PersistentPaperTradingSession.recover(
            config=config,
            persistence=persistence,
            portfolio_id=portfolio_id,
            fee_schedule=fee_schedule,
            fixed_fee_rate=fixed_fee_rate,
            fixed_adverse_slippage_percent=fixed_adverse_slippage_percent,
        )
        return cls(
            replay_spec_id=replay_spec_id,
            session=session,
            next_execution_ordinal=next_execution_ordinal,
        )

    @property
    def session(self) -> PersistentPaperTradingSession:
        return self._session

    @property
    def next_execution_ordinal(self) -> int:
        return self._next_execution_ordinal

    @property
    def execution_history(self) -> tuple[PaperExecution, ...]:
        return self._session.execution_history

    def last_execution_id(self) -> str | None:
        history = self._session.execution_history
        return history[-1].execution_id if history else None

    def current_entry_seq(self) -> int:
        return len(self._session.entries)

    def export_portfolio_state(self) -> dict[str, object]:
        return self._session.export_state()

    def snapshot(self, *, now: datetime | None = None) -> PortfolioState:
        return self._session.snapshot(now=now)

    def build_risk_context(
        self,
        *,
        currency: str,
        now: datetime,
        open_exposure: Decimal = Decimal("0"),
    ) -> RiskContext:
        """Build a fresh ``RiskContext`` using simulated-day UTC P&L from committed ledger entries.

        Resets automatically at 00:00:00 UTC each simulated day. Never confuses lifetime
        cumulative realized P&L with daily P&L.
        """
        from datetime import timedelta, timezone

        now_utc = now.astimezone(timezone.utc)
        day_start = datetime(now_utc.year, now_utc.month, now_utc.day, tzinfo=timezone.utc)
        day_end = day_start + timedelta(days=1)
        ccy = currency.upper()
        daily_pnl = sum(
            (
                entry.amount
                for entry in self._session.entries
                if entry.entry_type == "realized_pnl_adjustment"
                and entry.currency.upper() == ccy
                and day_start <= entry.timestamp.astimezone(timezone.utc) < day_end
            ),
            Decimal("0"),
        )
        return RiskContext(
            currency=ccy,
            daily_pnl=daily_pnl,
            open_exposure=open_exposure,
        )

    def apply_liquidity_consumption(
        self,
        book: OrderBookSnapshot,
        snapshot_event_hash: str,
    ) -> OrderBookSnapshot:
        """Return a copy of ``book`` with previously consumed depth subtracted."""
        ex = book.exchange.lower()
        sym = book.symbol.upper()

        def _adjust(levels: tuple[OrderBookLevel, ...], side: str) -> tuple[OrderBookLevel, ...]:
            adjusted: list[OrderBookLevel] = []
            for lvl in levels:
                key = (ex, sym, snapshot_event_hash, side, str(lvl.price))
                consumed = self._consumed_depth.get(key, Decimal("0"))
                remaining = lvl.quantity - consumed
                if remaining > Decimal("0"):
                    adjusted.append(OrderBookLevel(price=lvl.price, quantity=remaining))
            return tuple(adjusted)

        return OrderBookSnapshot(
            exchange=book.exchange,
            symbol=book.symbol,
            bids=_adjust(book.bids, "bid"),
            asks=_adjust(book.asks, "ask"),
            timestamp=book.timestamp,
        )

    def _record_consumed_from_execution(
        self,
        execution: PaperExecution,
        snapshot_hashes: Mapping[tuple[str, str], str],
    ) -> None:
        for fill in execution.fills:
            ex = fill.exchange_id.lower()
            sym = fill.symbol.upper()
            snap_hash = snapshot_hashes.get((ex, sym))
            if not snap_hash:
                continue
            book_side = "ask" if fill.side == "buy" else "bid"
            key = (ex, sym, snap_hash, book_side, str(fill.fill_price))
            prev = self._consumed_depth.get(key, Decimal("0"))
            self._consumed_depth[key] = prev + fill.filled_quantity

    def execute_if_eligible(
        self,
        decision: SyncDecision,
        *,
        order_books: Mapping[tuple[str, str], OrderBookSnapshot],
        clock_now: datetime,
    ) -> PersistedExecutionResult:
        """Execute and persist an approved ``SyncDecision`` atomically."""
        if not decision.approved or decision.evaluated_opportunity is None:
            raise ReplayError(
                "EXECUTION_NOT_AUTHORIZED: cannot execute an unapproved SyncDecision."
            )
        execution_id = f"{self._replay_spec_id[:16]}-exec-{self._next_execution_ordinal:08d}"
        opp_id = (
            getattr(decision.evaluated_opportunity.opportunity, "opportunity_id", None)
            or f"{self._replay_spec_id[:16]}-opp-{self._next_execution_ordinal:08d}"
        )
        request = PaperExecutionRequest(
            opportunity_id=opp_id,
            risk_decision=decision.evaluated_opportunity,
            requested_at=clock_now,
        )
        result = self._session.execute_approved(
            request,
            order_books=order_books,
            execution_id=execution_id,
            executed_at=clock_now,
        )
        snap_map = {(ex, sym): h for ex, sym, h in decision.snapshot_hashes}
        if not result.replayed:
            self._record_consumed_from_execution(result.execution, snap_map)
            self._next_execution_ordinal += 1
        return result

    def export_liquidity_consumption(self) -> dict[str, str]:
        return {
            "|".join(key): str(qty)
            for key, qty in sorted(self._consumed_depth.items())
        }

    def restore_liquidity_consumption(self, data: Mapping[str, str]) -> None:
        restored: dict[tuple[str, str, str, str, str], Decimal] = {}
        for compound, qty_str in data.items():
            parts = compound.split("|")
            if len(parts) != 5:
                raise ReplayError(f"INVALID_LIQUIDITY_CONSUMPTION_KEY: {compound!r}.")
            restored[(parts[0], parts[1], parts[2], parts[3], parts[4])] = Decimal(qty_str)
        self._consumed_depth = restored


__all__ = ["ReplayExecutionAdapter"]
