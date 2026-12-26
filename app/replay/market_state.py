"""Snapshot and incremental L2 book reconstruction state machine (Milestone 10.2b).

Per-``(exchange, symbol)`` state machine (architecture §6):
- ``UNINITIALIZED`` -> ``VALID_SNAPSHOT`` (on verified snapshot) or ``AWAITING_BASELINE`` (on delta).
- ``VALID_INCREMENTAL`` enforces contiguous ``prev_final_update_id`` and
  ``first_update_id == prev_final_update_id + 1`` with no gaps, overlaps, or repeats.
- Explicit ``l2_gap_policy``:
  - ``fail_on_gap`` (default): raises ``ReconstructionFailureError`` immediately.
  - ``resync_on_snapshot``: marks book ``INVALID_GAP`` / ``QUARANTINED`` (strictly
    non-executable, ``get_executable_book()`` returns ``None``) until a fresh verified
    full snapshot arrives; unsynced deltas are discarded and counted.
- Universal invariant: invalid, incomplete, stale, or quarantined books NEVER become executable.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.historical.models import (
    AvailabilityMode,
    HistoricalEvent,
    HistoricalOrderBookSnapshotEvent,
    IncrementalOrderBookDeltaEvent,
)
from app.replay.config import L2GapPolicy
from app.replay.exceptions import (
    LookAheadViolationError,
    ReconstructionFailureError,
    ReplayLimitExceededError,
)

BookState = Literal[
    "UNINITIALIZED",
    "VALID_SNAPSHOT",
    "AWAITING_BASELINE",
    "VALID_INCREMENTAL",
    "INVALID_GAP",
    "STALE",
    "QUARANTINED",
]

DEFAULT_MAX_RESYNC_RECORDS = 1_000

_EXECUTABLE_STATES = frozenset({"VALID_SNAPSHOT", "VALID_INCREMENTAL"})


class BookStateTransition(BaseModel):
    """Immutable record of a per-(exchange, symbol) state-machine transition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange: str
    symbol: str
    previous_state: BookState
    new_state: BookState
    event_type: str
    snapshot_event_hash: str | None = None
    reason: str | None = None


class ReconstructionResyncRecord(BaseModel):
    """Diagnostic record emitted when a book resynchronizes via a fresh full snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange: str
    symbol: str
    previous_state: BookState
    resynced_at_utc: datetime
    snapshot_event_hash: str


class _SymbolBookEntry:
    __slots__ = (
        "state",
        "bids",
        "asks",
        "last_ts",
        "last_final_update_id",
        "snapshot_event_hash",
    )

    def __init__(self) -> None:
        self.state: BookState = "UNINITIALIZED"
        self.bids: dict[Decimal, Decimal] = {}
        self.asks: dict[Decimal, Decimal] = {}
        self.last_ts: datetime | None = None
        self.last_final_update_id: int | None = None
        self.snapshot_event_hash: str | None = None

    def to_snapshot(self, exchange: str, symbol: str) -> OrderBookSnapshot | None:
        if self.last_ts is None:
            return None
        bid_levels = tuple(
            OrderBookLevel(price=p, quantity=q)
            for p, q in sorted(self.bids.items(), key=lambda kv: kv[0], reverse=True)
            if q > Decimal("0")
        )
        ask_levels = tuple(
            OrderBookLevel(price=p, quantity=q)
            for p, q in sorted(self.asks.items(), key=lambda kv: kv[0])
            if q > Decimal("0")
        )
        return OrderBookSnapshot(
            exchange=exchange,
            symbol=symbol,
            bids=bid_levels,
            asks=ask_levels,
            timestamp=self.last_ts,
        )

    def is_crossed(self) -> bool:
        if not self.bids or not self.asks:
            return False
        return max(self.bids.keys()) >= min(self.asks.keys())


class MarketStateReconstructor:
    """Reconstructs valid executable order books per ``(exchange, symbol)``."""

    def __init__(
        self,
        *,
        availability_mode: AvailabilityMode = "arrival_time",
        l2_gap_policy: L2GapPolicy = "fail_on_gap",
        max_active_symbols: int = 200,
        max_resync_records: int = DEFAULT_MAX_RESYNC_RECORDS,
    ) -> None:
        if max_active_symbols < 1:
            raise ValueError("max_active_symbols must be >= 1.")
        if max_resync_records < 0:
            raise ValueError("max_resync_records must be >= 0.")
        self._availability_mode = availability_mode
        self._l2_gap_policy = l2_gap_policy
        self._max_active_symbols = max_active_symbols
        self._max_resync_records = max_resync_records
        self._books: dict[tuple[str, str], _SymbolBookEntry] = {}
        self._dropped_unsynced_deltas: int = 0
        self._total_resync_count: int = 0
        self._resync_records: list[ReconstructionResyncRecord] = []
        self._resync_records_truncated: bool = False

    @property
    def l2_gap_policy(self) -> L2GapPolicy:
        return self._l2_gap_policy

    @property
    def dropped_unsynced_deltas(self) -> int:
        return self._dropped_unsynced_deltas

    @property
    def total_resync_count(self) -> int:
        """Exact total count of snapshot resynchronizations (never truncated)."""
        return self._total_resync_count

    @property
    def resync_records_truncated(self) -> bool:
        """True if one or more resync detail records were omitted due to retention cap."""
        return self._resync_records_truncated

    @property
    def resync_records(self) -> tuple[ReconstructionResyncRecord, ...]:
        """Bounded retained sample of snapshot resynchronization records."""
        return tuple(self._resync_records)

    def _get_or_create(self, exchange: str, symbol: str) -> _SymbolBookEntry:
        key = (exchange.lower(), symbol.upper())
        entry = self._books.get(key)
        if entry is None:
            if len(self._books) >= self._max_active_symbols:
                raise ReplayLimitExceededError(
                    f"MAX_ACTIVE_SYMBOLS_EXCEEDED: limit {self._max_active_symbols} exceeded."
                )
            entry = _SymbolBookEntry()
            self._books[key] = entry
        return entry

    def get_state(self, exchange: str, symbol: str) -> BookState:
        entry = self._books.get((exchange.lower(), symbol.upper()))
        return entry.state if entry is not None else "UNINITIALIZED"

    def get_snapshot_event_hash(self, exchange: str, symbol: str) -> str | None:
        entry = self._books.get((exchange.lower(), symbol.upper()))
        return entry.snapshot_event_hash if entry is not None else None

    def _handle_failure(
        self,
        entry: _SymbolBookEntry,
        *,
        exchange: str,
        symbol: str,
        code: str,
        new_state: BookState,
        detail: str,
        event_type: str,
    ) -> BookStateTransition:
        prev = entry.state
        if self._l2_gap_policy == "fail_on_gap":
            entry.state = new_state
            raise ReconstructionFailureError(f"{code}: {exchange} {symbol} — {detail}")
        entry.state = new_state
        entry.last_final_update_id = None
        return BookStateTransition(
            exchange=exchange,
            symbol=symbol,
            previous_state=prev,
            new_state=new_state,
            event_type=event_type,
            snapshot_event_hash=entry.snapshot_event_hash,
            reason=f"{code}: {detail}",
        )

    def apply(
        self,
        event: HistoricalEvent,
        *,
        effective_ts: datetime,
        payload_sha256: str,
    ) -> BookStateTransition:
        """Apply one verified historical event to the reconstructed book state."""
        exchange = event.exchange.lower()
        symbol = event.symbol.upper()
        entry = self._get_or_create(exchange, symbol)
        prev = entry.state

        if isinstance(event, HistoricalOrderBookSnapshotEvent):
            new_bids = {lvl.price: lvl.quantity for lvl in event.bids if lvl.quantity > Decimal("0")}
            new_asks = {lvl.price: lvl.quantity for lvl in event.asks if lvl.quantity > Decimal("0")}
            if new_bids and new_asks and max(new_bids.keys()) >= min(new_asks.keys()):
                return self._handle_failure(
                    entry,
                    exchange=exchange,
                    symbol=symbol,
                    code="CROSSED_ORDER_BOOK",
                    new_state="QUARANTINED",
                    detail="best_bid >= best_ask in snapshot.",
                    event_type=event.event_type,
                )

            if prev in ("INVALID_GAP", "QUARANTINED"):
                self._total_resync_count += 1
                if len(self._resync_records) < self._max_resync_records:
                    self._resync_records.append(
                        ReconstructionResyncRecord(
                            exchange=exchange,
                            symbol=symbol,
                            previous_state=prev,
                            resynced_at_utc=effective_ts,
                            snapshot_event_hash=payload_sha256,
                        )
                    )
                else:
                    self._resync_records_truncated = True

            entry.bids = new_bids
            entry.asks = new_asks
            entry.last_ts = effective_ts
            entry.last_final_update_id = event.sequence_id
            entry.snapshot_event_hash = payload_sha256
            entry.state = "VALID_SNAPSHOT"
            return BookStateTransition(
                exchange=exchange,
                symbol=symbol,
                previous_state=prev,
                new_state="VALID_SNAPSHOT",
                event_type=event.event_type,
                snapshot_event_hash=payload_sha256,
            )

        if isinstance(event, IncrementalOrderBookDeltaEvent):
            if prev == "UNINITIALIZED":
                entry.state = "AWAITING_BASELINE"
                self._dropped_unsynced_deltas += 1
                return BookStateTransition(
                    exchange=exchange,
                    symbol=symbol,
                    previous_state=prev,
                    new_state="AWAITING_BASELINE",
                    event_type=event.event_type,
                    reason="NO_BASELINE_SNAPSHOT",
                )

            if prev in ("INVALID_GAP", "QUARANTINED"):
                self._dropped_unsynced_deltas += 1
                return BookStateTransition(
                    exchange=exchange,
                    symbol=symbol,
                    previous_state=prev,
                    new_state=prev,
                    event_type=event.event_type,
                    reason="DROPPED_UNSYNCED_DELTA",
                )

            expected_prev = entry.last_final_update_id
            if expected_prev is not None:
                if (
                    event.prev_final_update_id is not None
                    and event.prev_final_update_id != expected_prev
                ):
                    return self._handle_failure(
                        entry,
                        exchange=exchange,
                        symbol=symbol,
                        code="L2_PREDECESSOR_MISMATCH",
                        new_state="INVALID_GAP",
                        detail=(
                            f"expected prev_final_update_id={expected_prev}, "
                            f"got {event.prev_final_update_id}."
                        ),
                        event_type=event.event_type,
                    )
                if event.first_update_id != expected_prev + 1:
                    return self._handle_failure(
                        entry,
                        exchange=exchange,
                        symbol=symbol,
                        code="L2_SEQUENCE_GAP",
                        new_state="INVALID_GAP",
                        detail=(
                            f"expected first_update_id={expected_prev + 1}, "
                            f"got {event.first_update_id}."
                        ),
                        event_type=event.event_type,
                    )

            for lvl in event.bid_updates:
                if lvl.quantity == Decimal("0"):
                    entry.bids.pop(lvl.price, None)
                else:
                    entry.bids[lvl.price] = lvl.quantity
            for lvl in event.ask_updates:
                if lvl.quantity == Decimal("0"):
                    entry.asks.pop(lvl.price, None)
                else:
                    entry.asks[lvl.price] = lvl.quantity

            if entry.is_crossed():
                return self._handle_failure(
                    entry,
                    exchange=exchange,
                    symbol=symbol,
                    code="CROSSED_ORDER_BOOK",
                    new_state="QUARANTINED",
                    detail="best_bid >= best_ask after incremental delta.",
                    event_type=event.event_type,
                )

            entry.last_ts = effective_ts
            entry.last_final_update_id = event.final_update_id
            entry.snapshot_event_hash = payload_sha256
            entry.state = "VALID_INCREMENTAL"
            return BookStateTransition(
                exchange=exchange,
                symbol=symbol,
                previous_state=prev,
                new_state="VALID_INCREMENTAL",
                event_type=event.event_type,
                snapshot_event_hash=payload_sha256,
            )

        return BookStateTransition(
            exchange=exchange,
            symbol=symbol,
            previous_state=prev,
            new_state=prev,
            event_type=event.event_type,
            snapshot_event_hash=entry.snapshot_event_hash,
            reason="IGNORED_NON_BOOK_EVENT",
        )

    def get_executable_book(
        self,
        exchange: str,
        symbol: str,
        *,
        now: datetime,
        max_age_seconds: Decimal,
    ) -> OrderBookSnapshot | None:
        """Return an executable ``OrderBookSnapshot`` or ``None`` if unavailable/invalid/stale."""
        key = (exchange.lower(), symbol.upper())
        entry = self._books.get(key)
        if entry is None or entry.state not in _EXECUTABLE_STATES or entry.last_ts is None:
            return None
        if entry.last_ts > now:
            raise LookAheadViolationError(
                f"LOOK_AHEAD_BOOK: book for {exchange} {symbol} has timestamp "
                f"{entry.last_ts.isoformat()} after simulation clock {now.isoformat()}."
            )
        age = Decimal(str((now - entry.last_ts).total_seconds()))
        if age > max_age_seconds:
            entry.state = "STALE"
            return None
        return entry.to_snapshot(key[0], key[1])

    def export_state(self) -> dict[str, object]:
        """Export JSON-serializable reconstruction state for checkpointing."""
        books_out: dict[str, object] = {}
        for (ex, sym), entry in sorted(self._books.items()):
            books_out[f"{ex}|{sym}"] = {
                "state": entry.state,
                "bids": [[str(p), str(q)] for p, q in sorted(entry.bids.items(), reverse=True)],
                "asks": [[str(p), str(q)] for p, q in sorted(entry.asks.items())],
                "last_ts": entry.last_ts.isoformat() if entry.last_ts is not None else None,
                "last_final_update_id": entry.last_final_update_id,
                "snapshot_event_hash": entry.snapshot_event_hash,
            }
        return {
            "books": books_out,
            "dropped_unsynced_deltas": self._dropped_unsynced_deltas,
            "total_resync_count": self._total_resync_count,
            "resync_records_truncated": self._resync_records_truncated,
            "resync_records": [r.model_dump(mode="json") for r in self._resync_records],
        }

    def restore_state(self, state: dict[str, object]) -> None:
        """Restore reconstruction state from a verified checkpoint snapshot."""
        self._books.clear()
        raw_books = state.get("books", {})
        if not isinstance(raw_books, dict):
            raise ReconstructionFailureError("INVALID_MARKET_STATE_SNAPSHOT: 'books' must be a dict.")
        for compound_key, payload in raw_books.items():
            if not isinstance(compound_key, str) or "|" not in compound_key:
                raise ReconstructionFailureError(f"INVALID_BOOK_KEY: {compound_key!r}.")
            ex, sym = compound_key.split("|", 1)
            entry = _SymbolBookEntry()
            entry.state = payload["state"]
            entry.bids = {Decimal(p): Decimal(q) for p, q in payload["bids"]}
            entry.asks = {Decimal(p): Decimal(q) for p, q in payload["asks"]}
            entry.last_ts = (
                datetime.fromisoformat(payload["last_ts"])
                if payload["last_ts"] is not None
                else None
            )
            entry.last_final_update_id = payload["last_final_update_id"]
            entry.snapshot_event_hash = payload["snapshot_event_hash"]
            self._books[(ex, sym)] = entry
        self._dropped_unsynced_deltas = int(state.get("dropped_unsynced_deltas", 0))
        self._total_resync_count = int(state.get("total_resync_count", 0))
        self._resync_records_truncated = bool(state.get("resync_records_truncated", False))
        raw_resyncs = state.get("resync_records", [])
        if isinstance(raw_resyncs, list):
            self._resync_records = [
                ReconstructionResyncRecord.model_validate(item) for item in raw_resyncs
            ]
        else:
            self._resync_records = []


__all__ = [
    "DEFAULT_MAX_RESYNC_RECORDS",
    "BookState",
    "BookStateTransition",
    "MarketStateReconstructor",
    "ReconstructionResyncRecord",
]
