"""Deterministic multi-session event scheduler and tie-breaker (Milestone 10.2a.1).

Ordering contract (architecture §5):
- ``arrival_time`` mode:
  1. Ordered by ``ingestion_timestamp_utc`` (missing raises ``DatasetIntegrityError``).
  2. Within the same ``collector_session_id``, ``capture_sequence`` (and
     ``capture_monotonic_ns`` when present) takes precedence across ALL symbols and
     exchanges over alphabetical ``(exchange, symbol)``.
  3. Contradiction between ``ingestion_timestamp_utc`` order and within-session
     ``capture_sequence`` order (or ``capture_monotonic_ns`` order) raises
     ``OrderingContradictionError`` immediately.
  4. Cross-session timestamp ties NEVER compare ``capture_sequence`` across different
     sessions. Ties break deterministically by ``(collector_session_id, payload_sha256)``
     and emit an explicit ``AmbiguityRecord(reason="CROSS_SESSION_TIMESTAMP_TIE")``.
- ``exchange_time`` mode:
  - Ordered by ``(exchange_timestamp_utc, exchange, symbol, sequence_id, payload_sha256)``.
  - Ties across different venues or missing ``sequence_id`` emit an ``AmbiguityRecord``.
- Never uses UUIDs, random identifiers, or wall-clock APIs as chronological evidence.

Ambiguity aggregation and bounded diagnostic retention:
- Tie groups are accumulated per active ``effective_ts`` while events for that timestamp
  may still arrive. A complete, immutable ``AmbiguityRecord`` (with deterministically
  sorted participating ``sessions`` and distinct ``payload_hashes``) is finalized only
  when the timestamp is closed (via ``pop_ready()`` watermark cutoff, ``drain()``, or
  bounded eviction of closed ``buffered_count == 0`` groups during ``pop_next()``).
- Aggregate counts vs. retained samples:
  - ``total_ambiguity_events`` and ``late_dropped_events`` are exact O(1) counters
    across the full replay stream.
  - ``ambiguous_ordering_events()`` and ``late_event_records`` return bounded retained
    detailed samples capped at ``max_retained_ambiguity_records`` and
    ``max_retained_late_records``.
  - When any cap is reached, ``ambiguity_records_truncated`` /
    ``late_records_truncated`` (or ``AmbiguityRecord.payload_hashes_truncated``) is
    explicitly set to ``True``. Diagnostics are never silently discarded.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.data.models import _normalize_utc_timestamp
from app.historical.models import (
    DEFAULT_MAX_REORDER_BUFFER_EVENTS,
    AvailabilityMode,
)
from app.replay.config import DEFAULT_MAX_REORDER_WINDOW_MS
from app.replay.exceptions import (
    OrderingContradictionError,
    ReplayLimitExceededError,
)
from app.replay.source import ScheduledEnvelope, resolve_effective_timestamp

DEFAULT_MAX_RETAINED_AMBIGUITY_RECORDS = 1_000
DEFAULT_MAX_RETAINED_LATE_RECORDS = 1_000
DEFAULT_MAX_PAYLOAD_HASHES_PER_TIE = 1_000

AmbiguityReason = Literal["CROSS_SESSION_TIMESTAMP_TIE", "EXCHANGE_TIME_TIE"]


class AmbiguityRecord(BaseModel):
    """Complete immutable record of a finalized ambiguous timestamp tie group."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: AmbiguityReason
    effective_ts: datetime
    sessions: tuple[str, ...] = ()
    tie_break_key: str
    payload_hashes: tuple[str, ...] = ()
    payload_hashes_truncated: bool = False


class LateEventRecord(BaseModel):
    """Explicit record of an event arriving behind the committed watermark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_ts: datetime
    watermark_ts: datetime
    exchange: str
    symbol: str
    collector_session_id: str | None = None
    payload_sha256: str = Field(..., min_length=64, max_length=64)


class _TieGroupAccumulator:
    """Mutable internal accumulator for one unfinalized ``effective_ts`` tie group."""

    __slots__ = (
        "groups",
        "payload_hashes",
        "payload_hashes_truncated",
        "has_missing_seq",
        "event_count",
        "buffered_count",
    )

    def __init__(self) -> None:
        self.groups: set[str] = set()
        self.payload_hashes: set[str] = set()
        self.payload_hashes_truncated: bool = False
        self.has_missing_seq: bool = False
        self.event_count: int = 0
        self.buffered_count: int = 0


def _arrival_sort_key(envelope: ScheduledEnvelope) -> tuple[object, ...]:
    """Canonical arrival-time key preserving intra-session sequence over exchange/symbol.

    Note: ``session_id`` precedes ``capture_seq_rank``, so ``capture_sequence`` is NEVER
    compared across distinct collector sessions.
    """
    ev = envelope.event
    session_id = ev.collector_session_id or ""
    capture_seq_rank = (0, ev.capture_sequence) if ev.capture_sequence is not None else (1, 0)
    capture_mono_rank = (
        (0, ev.capture_monotonic_ns) if ev.capture_monotonic_ns is not None else (1, 0)
    )
    return (
        envelope.effective_ts,
        session_id,
        capture_seq_rank,
        capture_mono_rank,
        ev.exchange,
        ev.symbol,
        envelope.payload_sha256,
    )


def _exchange_sort_key(envelope: ScheduledEnvelope) -> tuple[object, ...]:
    """Canonical exchange-time key matching architecture §5.2."""
    ev = envelope.event
    seq_rank = (0, ev.sequence_id) if ev.sequence_id is not None else (1, 0)
    return (
        envelope.effective_ts,
        ev.exchange,
        ev.symbol,
        seq_rank,
        envelope.payload_sha256,
    )


class _HeapEntry:
    __slots__ = ("sort_key", "envelope")

    def __init__(self, sort_key: tuple[object, ...], envelope: ScheduledEnvelope) -> None:
        self.sort_key = sort_key
        self.envelope = envelope

    def __lt__(self, other: "_HeapEntry") -> bool:
        return self.sort_key < other.sort_key


class EventScheduler:
    """Bounded deterministic min-heap event scheduler with contradiction & tie tracking."""

    def __init__(
        self,
        *,
        availability_mode: AvailabilityMode = "arrival_time",
        max_reorder_buffer_events: int = DEFAULT_MAX_REORDER_BUFFER_EVENTS,
        max_reorder_window_ms: int = DEFAULT_MAX_REORDER_WINDOW_MS,
        max_retained_ambiguity_records: int = DEFAULT_MAX_RETAINED_AMBIGUITY_RECORDS,
        max_retained_late_records: int = DEFAULT_MAX_RETAINED_LATE_RECORDS,
        max_payload_hashes_per_tie: int = DEFAULT_MAX_PAYLOAD_HASHES_PER_TIE,
    ) -> None:
        if max_reorder_buffer_events < 1:
            raise ValueError("max_reorder_buffer_events must be >= 1.")
        if max_reorder_window_ms < 0:
            raise ValueError("max_reorder_window_ms must be >= 0.")
        if max_retained_ambiguity_records < 0:
            raise ValueError("max_retained_ambiguity_records must be >= 0.")
        if max_retained_late_records < 0:
            raise ValueError("max_retained_late_records must be >= 0.")
        if max_payload_hashes_per_tie < 1:
            raise ValueError("max_payload_hashes_per_tie must be >= 1.")

        self._availability_mode = availability_mode
        self._max_reorder_buffer_events = max_reorder_buffer_events
        self._max_reorder_window_ms = max_reorder_window_ms
        self._max_retained_ambiguity_records = max_retained_ambiguity_records
        self._max_retained_late_records = max_retained_late_records
        self._max_payload_hashes_per_tie = max_payload_hashes_per_tie
        # Cap unfinalized timestamp accumulators so pop_next()-only loops stay bounded.
        self._max_active_tie_groups = max_reorder_buffer_events

        self._heap: list[_HeapEntry] = []
        self._last_watermark_ts: datetime | None = None

        # Exact aggregate counters (O(1) memory).
        self._total_late_events: int = 0
        self._total_ambiguity_events: int = 0

        # Bounded retained diagnostic samples + explicit truncation flags.
        self._late_records: list[LateEventRecord] = []
        self._late_records_truncated: bool = False
        self._ambiguity_records: list[AmbiguityRecord] = []
        self._ambiguity_records_truncated: bool = False

        # Active (unfinalized) tie-group accumulators keyed by effective_ts.
        self._active_ties: dict[datetime, _TieGroupAccumulator] = {}

        # Per-session emitted bounds for arrival_time contradiction detection:
        # session_id -> (max_seq, ts_at_max_seq, mono_at_max_seq)
        self._session_emitted: dict[str, tuple[int, datetime, int | None]] = {}
        # Active buffered sequence points per session:
        # session_id -> list of (capture_sequence, effective_ts, capture_monotonic_ns)
        self._session_buffered: dict[str, list[tuple[int, datetime, int | None]]] = defaultdict(
            list
        )

    @property
    def availability_mode(self) -> AvailabilityMode:
        return self._availability_mode

    @property
    def pending_count(self) -> int:
        return len(self._heap)

    @property
    def active_tie_group_count(self) -> int:
        """Number of unfinalized timestamp tie-group accumulators currently held in memory."""
        return len(self._active_ties)

    @property
    def total_ambiguity_events(self) -> int:
        """Exact total number of finalized ambiguous timestamp tie groups."""
        return self._total_ambiguity_events

    @property
    def ambiguity_records_truncated(self) -> bool:
        """True if one or more finalized ambiguity records were omitted due to retention cap."""
        return self._ambiguity_records_truncated

    @property
    def late_dropped_events(self) -> int:
        """Exact total number of late events dropped behind the committed watermark."""
        return self._total_late_events

    @property
    def late_records_truncated(self) -> bool:
        """True if one or more late-event detail records were omitted due to retention cap."""
        return self._late_records_truncated

    @property
    def late_event_records(self) -> tuple[LateEventRecord, ...]:
        """Bounded retained sample of late-event detail records."""
        return tuple(self._late_records)

    @property
    def last_watermark_ts(self) -> datetime | None:
        return self._last_watermark_ts

    def ambiguous_ordering_events(self) -> tuple[AmbiguityRecord, ...]:
        """Return bounded retained finalized ambiguous timestamp tie records.

        Records are emitted in deterministic ascending ``effective_ts`` order only
        after their tie group is closed. Check ``total_ambiguity_events`` and
        ``ambiguity_records_truncated`` to distinguish exact counts from retained samples.
        """
        return tuple(self._ambiguity_records)

    def _validate_session_order(self, envelope: ScheduledEnvelope) -> None:
        """Detect within-session timestamp or monotonic contradiction vs. capture_sequence."""
        if self._availability_mode != "arrival_time":
            return
        ev = envelope.event
        session_id = ev.collector_session_id
        seq = ev.capture_sequence
        if session_id is None or seq is None:
            return
        ts = envelope.effective_ts
        mono = ev.capture_monotonic_ns

        # Check against previously emitted high-water mark for this session.
        emitted = self._session_emitted.get(session_id)
        if emitted is not None:
            prev_seq, prev_ts, prev_mono = emitted
            if seq > prev_seq and ts < prev_ts:
                raise OrderingContradictionError(
                    f"TIMESTAMP_SEQUENCE_CONTRADICTION: session '{session_id}' seq {seq} "
                    f"({ts.isoformat()}) follows seq {prev_seq} ({prev_ts.isoformat()}) "
                    "with an earlier ingestion timestamp."
                )
            if seq < prev_seq and ts > prev_ts:
                raise OrderingContradictionError(
                    f"TIMESTAMP_SEQUENCE_CONTRADICTION: session '{session_id}' seq {seq} "
                    f"({ts.isoformat()}) precedes seq {prev_seq} ({prev_ts.isoformat()}) "
                    "with a later ingestion timestamp."
                )
            if mono is not None and prev_mono is not None:
                if (seq > prev_seq and mono < prev_mono) or (seq < prev_seq and mono > prev_mono):
                    raise OrderingContradictionError(
                        f"MONOTONIC_SEQUENCE_CONTRADICTION: session '{session_id}' seq {seq} "
                        f"monotonic_ns={mono} contradicts seq {prev_seq} monotonic_ns={prev_mono}."
                    )

        # Check against all currently buffered sequence points in the same session.
        for other_seq, other_ts, other_mono in self._session_buffered.get(session_id, ()):
            if seq < other_seq and ts > other_ts:
                raise OrderingContradictionError(
                    f"TIMESTAMP_SEQUENCE_CONTRADICTION: session '{session_id}' seq {seq} "
                    f"({ts.isoformat()}) precedes seq {other_seq} ({other_ts.isoformat()}) "
                    "with a later ingestion timestamp."
                )
            if seq > other_seq and ts < other_ts:
                raise OrderingContradictionError(
                    f"TIMESTAMP_SEQUENCE_CONTRADICTION: session '{session_id}' seq {seq} "
                    f"({ts.isoformat()}) follows seq {other_seq} ({other_ts.isoformat()}) "
                    "with an earlier ingestion timestamp."
                )
            if mono is not None and other_mono is not None:
                if (seq < other_seq and mono > other_mono) or (
                    seq > other_seq and mono < other_mono
                ):
                    raise OrderingContradictionError(
                        f"MONOTONIC_SEQUENCE_CONTRADICTION: session '{session_id}' seq {seq} "
                        f"monotonic_ns={mono} contradicts seq {other_seq} "
                        f"monotonic_ns={other_mono}."
                    )

    def _accumulate_tie_event(self, envelope: ScheduledEnvelope) -> None:
        ts = envelope.effective_ts
        ev = envelope.event
        acc = self._active_ties.get(ts)
        if acc is None:
            acc = _TieGroupAccumulator()
            self._active_ties[ts] = acc

        if self._availability_mode == "arrival_time":
            acc.groups.add(ev.collector_session_id or "")
        else:
            acc.groups.add(f"{ev.exchange}:{ev.symbol}")
            if ev.sequence_id is None:
                acc.has_missing_seq = True

        acc.event_count += 1
        acc.buffered_count += 1

        if envelope.payload_sha256 not in acc.payload_hashes:
            if len(acc.payload_hashes) < self._max_payload_hashes_per_tie:
                acc.payload_hashes.add(envelope.payload_sha256)
            else:
                acc.payload_hashes_truncated = True

    def _finalize_timestamp(self, ts: datetime) -> None:
        acc = self._active_ties.pop(ts, None)
        if acc is None:
            return

        if self._availability_mode == "arrival_time":
            is_ambiguous = len(acc.groups) > 1
            reason: AmbiguityReason = "CROSS_SESSION_TIMESTAMP_TIE"
            tie_break_key = "session_id_and_payload_sha256"
        else:
            is_ambiguous = acc.event_count > 1 and (len(acc.groups) > 1 or acc.has_missing_seq)
            reason = "EXCHANGE_TIME_TIE"
            tie_break_key = "exchange_symbol_sequence_and_payload_sha256"

        if not is_ambiguous:
            return

        self._total_ambiguity_events += 1
        if len(self._ambiguity_records) < self._max_retained_ambiguity_records:
            self._ambiguity_records.append(
                AmbiguityRecord(
                    reason=reason,
                    effective_ts=ts,
                    sessions=tuple(sorted(acc.groups)),
                    tie_break_key=tie_break_key,
                    payload_hashes=tuple(sorted(acc.payload_hashes)),
                    payload_hashes_truncated=acc.payload_hashes_truncated,
                )
            )
        else:
            self._ambiguity_records_truncated = True

    def _finalize_closed_ties(self, *, cutoff: datetime | None = None, finalize_all: bool = False) -> None:
        to_finalize: list[datetime] = []
        for ts, acc in self._active_ties.items():
            if acc.buffered_count > 0:
                continue
            if finalize_all or (cutoff is not None and ts <= cutoff):
                to_finalize.append(ts)
        for ts in sorted(to_finalize):
            self._finalize_timestamp(ts)

    def _evict_excess_closed_ties(self) -> None:
        """Bound unfinalized tie-group memory when callers pop via ``pop_next()`` only."""
        if len(self._active_ties) <= self._max_active_tie_groups:
            return
        closed = sorted(ts for ts, acc in self._active_ties.items() if acc.buffered_count == 0)
        excess = len(self._active_ties) - self._max_active_tie_groups
        for ts in closed[:excess]:
            self._finalize_timestamp(ts)

    def _on_emit(self, envelope: ScheduledEnvelope) -> None:
        ts = envelope.effective_ts
        acc = self._active_ties.get(ts)
        if acc is not None and acc.buffered_count > 0:
            acc.buffered_count -= 1

        if self._availability_mode != "arrival_time":
            return
        ev = envelope.event
        session_id = ev.collector_session_id
        seq = ev.capture_sequence
        if session_id is None or seq is None:
            return
        prev = self._session_emitted.get(session_id)
        if prev is None or seq >= prev[0]:
            self._session_emitted[session_id] = (
                seq,
                ts,
                ev.capture_monotonic_ns,
            )
        buffered = self._session_buffered.get(session_id)
        if buffered:
            try:
                buffered.remove((seq, ts, ev.capture_monotonic_ns))
            except ValueError:
                pass
            if not buffered:
                del self._session_buffered[session_id]

    def push(self, envelope: ScheduledEnvelope) -> bool:
        """Push an envelope into the bounded scheduler buffer.

        Returns ``False`` if the event is late (behind the committed watermark). Late
        events always increment ``late_dropped_events``; detailed records are retained
        up to ``max_retained_late_records``. Returns ``True`` if queued.
        """
        effective_ts = resolve_effective_timestamp(envelope.event, self._availability_mode)
        if envelope.effective_ts != effective_ts:
            envelope = envelope.model_copy(update={"effective_ts": effective_ts})

        if self._last_watermark_ts is not None and envelope.effective_ts < self._last_watermark_ts:
            self._total_late_events += 1
            if len(self._late_records) < self._max_retained_late_records:
                self._late_records.append(
                    LateEventRecord(
                        effective_ts=envelope.effective_ts,
                        watermark_ts=self._last_watermark_ts,
                        exchange=envelope.event.exchange,
                        symbol=envelope.event.symbol,
                        collector_session_id=envelope.event.collector_session_id,
                        payload_sha256=envelope.payload_sha256,
                    )
                )
            else:
                self._late_records_truncated = True
            return False

        if len(self._heap) >= self._max_reorder_buffer_events:
            raise ReplayLimitExceededError(
                f"REORDER_BUFFER_LIMIT_EXCEEDED: buffer capacity "
                f"{self._max_reorder_buffer_events} exceeded."
            )

        self._validate_session_order(envelope)
        self._accumulate_tie_event(envelope)

        if (
            self._availability_mode == "arrival_time"
            and envelope.event.collector_session_id is not None
            and envelope.event.capture_sequence is not None
        ):
            self._session_buffered[envelope.event.collector_session_id].append(
                (
                    envelope.event.capture_sequence,
                    envelope.effective_ts,
                    envelope.event.capture_monotonic_ns,
                )
            )

        sort_key = (
            _arrival_sort_key(envelope)
            if self._availability_mode == "arrival_time"
            else _exchange_sort_key(envelope)
        )
        heapq.heappush(self._heap, _HeapEntry(sort_key, envelope))
        return True

    def pop_ready(self, watermark_ts: datetime | str) -> list[ScheduledEnvelope]:
        """Advance watermark, pop ready events, and finalize closed tie groups."""
        if isinstance(watermark_ts, (bool, int, float)):
            raise OrderingContradictionError(
                "NON_MONOTONIC_WATERMARK: watermark must be a timezone-aware UTC datetime."
            )
        wm = _normalize_utc_timestamp(watermark_ts)
        if self._last_watermark_ts is not None and wm < self._last_watermark_ts:
            raise OrderingContradictionError(
                f"NON_MONOTONIC_WATERMARK: cannot move watermark backward from "
                f"{self._last_watermark_ts.isoformat()} to {wm.isoformat()}."
            )
        self._last_watermark_ts = wm
        cutoff = wm - timedelta(milliseconds=self._max_reorder_window_ms)
        ready: list[ScheduledEnvelope] = []
        while self._heap and self._heap[0].envelope.effective_ts <= cutoff:
            entry = heapq.heappop(self._heap)
            self._on_emit(entry.envelope)
            ready.append(entry.envelope)
        self._finalize_closed_ties(cutoff=cutoff)
        return ready

    def pop_next(self) -> ScheduledEnvelope | None:
        """Pop and return the single earliest buffered envelope, or ``None`` if empty."""
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        self._on_emit(entry.envelope)
        if self._last_watermark_ts is not None and entry.envelope.effective_ts < self._last_watermark_ts:
            self._finalize_closed_ties(cutoff=entry.envelope.effective_ts)
        self._evict_excess_closed_ties()
        return entry.envelope

    def drain(self) -> list[ScheduledEnvelope]:
        """Drain all remaining buffered envelopes in canonical order and finalize all tie groups."""
        out: list[ScheduledEnvelope] = []
        while self._heap:
            entry = heapq.heappop(self._heap)
            self._on_emit(entry.envelope)
            out.append(entry.envelope)
        self._finalize_closed_ties(finalize_all=True)
        return out


__all__ = [
    "DEFAULT_MAX_PAYLOAD_HASHES_PER_TIE",
    "DEFAULT_MAX_RETAINED_AMBIGUITY_RECORDS",
    "DEFAULT_MAX_RETAINED_LATE_RECORDS",
    "AmbiguityReason",
    "AmbiguityRecord",
    "EventScheduler",
    "LateEventRecord",
]
