"""Execution-time synchronization, venue-skew gate, and fresh risk reauthorization (Milestone 10.2b).

Enforces architecture §7.2:
- Never reuses decision-time opportunity or risk approvals as execution-time authorization.
- Retrieves currently eligible synchronized books from ``MarketStateReconstructor``
  enforcing ``max_book_age_seconds`` and cross-exchange ``max_venue_skew_ms``.
- Recalculates the concrete opportunity using existing strategy engines with ``now=clock_now``.
- Calls ``evaluate_opportunity(recalculated, risk_engine, fresh_risk_context, now=clock_now)``
  so ``PaperTradingEngine.build_orders()`` always receives a fresh ``EvaluatedOpportunity``.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Callable, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from app.data.models import OrderBookSnapshot
from app.risk.engine import RiskEngine
from app.risk.integration import EvaluatedOpportunity, OpportunityType, evaluate_opportunity
from app.risk.models import RiskContext
from app.replay.config import SyncConfig
from app.replay.market_state import MarketStateReconstructor

RecalculateFn = Callable[
    [Mapping[tuple[str, str], OrderBookSnapshot], datetime],
    OpportunityType | None,
]


class SyncDecision(BaseModel):
    """Outcome of synchronizing books and reauthorizing a candidate at execution time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    status: Literal["approved", "rejected"]
    rejection_reasons: tuple[str, ...] = ()
    evaluated_opportunity: EvaluatedOpportunity | None = None
    venue_skew_ms: int | None = None
    snapshot_hashes: tuple[tuple[str, str, str], ...] = ()


class ExecutionSynchronizer:
    """Validates synchronized books, venue skew, and freshly reauthorizes risk."""

    def __init__(self, sync_config: SyncConfig) -> None:
        self._sync_config = sync_config

    @property
    def sync_config(self) -> SyncConfig:
        return self._sync_config

    def evaluate_candidate(
        self,
        *,
        required_legs: Sequence[tuple[str, str]],
        market_state: MarketStateReconstructor,
        recalculate: RecalculateFn,
        risk_engine: RiskEngine,
        risk_context: RiskContext,
        clock_now: datetime,
        transform_book: Callable[[OrderBookSnapshot, str], OrderBookSnapshot] | None = None,
    ) -> tuple[SyncDecision, dict[tuple[str, str], OrderBookSnapshot]]:
        """Retrieve synchronized books, recalculate opportunity, and reauthorize risk."""
        reasons: list[str] = []
        books: dict[tuple[str, str], OrderBookSnapshot] = {}
        snap_hashes: list[tuple[str, str, str]] = []
        distinct_exchanges: set[str] = set()

        for exchange, symbol in required_legs:
            key = (exchange.lower(), symbol.upper())
            distinct_exchanges.add(key[0])
            book = market_state.get_executable_book(
                key[0],
                key[1],
                now=clock_now,
                max_age_seconds=self._sync_config.max_book_age_seconds,
            )
            if book is None:
                state = market_state.get_state(key[0], key[1])
                if state == "STALE":
                    reasons.append(f"STALE_EXECUTION_BOOK:{key[0]}:{key[1]}")
                else:
                    reasons.append(f"BOOK_UNAVAILABLE:{key[0]}:{key[1]}:{state}")
                continue
            snap_hash = market_state.get_snapshot_event_hash(key[0], key[1]) or ""
            if transform_book is not None and snap_hash:
                book = transform_book(book, snap_hash)
            books[key] = book
            snap_hashes.append((key[0], key[1], snap_hash))

        venue_skew_ms: int | None = None
        if len(distinct_exchanges) > 1 and len(books) >= 2:
            timestamps = [b.timestamp for b in books.values()]
            skew_s = (max(timestamps) - min(timestamps)).total_seconds()
            venue_skew_ms = int(round(skew_s * 1000))
            if (
                self._sync_config.max_venue_skew_ms is not None
                and venue_skew_ms > self._sync_config.max_venue_skew_ms
            ):
                reasons.append(
                    f"VENUE_SKEW_EXCEEDED:{venue_skew_ms}ms>{self._sync_config.max_venue_skew_ms}ms"
                )

        if reasons:
            return (
                SyncDecision(
                    approved=False,
                    status="rejected",
                    rejection_reasons=tuple(reasons),
                    venue_skew_ms=venue_skew_ms,
                    snapshot_hashes=tuple(snap_hashes),
                ),
                books,
            )

        recalculated = recalculate(books, clock_now)
        if recalculated is None:
            return (
                SyncDecision(
                    approved=False,
                    status="rejected",
                    rejection_reasons=("OPPORTUNITY_UNAVAILABLE_AT_EXECUTION",),
                    venue_skew_ms=venue_skew_ms,
                    snapshot_hashes=tuple(snap_hashes),
                ),
                books,
            )

        evaluated = evaluate_opportunity(
            recalculated,
            risk_engine,
            risk_context,
            now=clock_now,
        )
        assessment = evaluated.risk_assessment
        if not assessment.approved or assessment.risk_status != "approved":
            return (
                SyncDecision(
                    approved=False,
                    status="rejected",
                    rejection_reasons=assessment.rejection_reasons
                    or ("RISK_REJECTED_AT_EXECUTION",),
                    evaluated_opportunity=evaluated,
                    venue_skew_ms=venue_skew_ms,
                    snapshot_hashes=tuple(snap_hashes),
                ),
                books,
            )

        return (
            SyncDecision(
                approved=True,
                status="approved",
                evaluated_opportunity=evaluated,
                venue_skew_ms=venue_skew_ms,
                snapshot_hashes=tuple(snap_hashes),
            ),
            books,
        )


__all__ = [
    "ExecutionSynchronizer",
    "RecalculateFn",
    "SyncDecision",
]
