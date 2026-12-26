"""Deterministic multi-session event scheduler and tie-breaker (Milestone 10.2a).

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

AmbiguityReason = Literal["CROSS_SESSION_TIMESTAMP_TIE", "EXCHANGE_TIME_TIE"]


class AmbiguityRecord(BaseModel):
    """Explicit record of an ambiguous event ordering tie broken deterministically."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: AmbiguityReason
    effective_ts: datetime
    sessions: tuple[str, ...] = ()
    tie_break_key: str
    payload_hashes: tuple[str, ...] = ()


class LateEventRecord(BaseModel):
    """Explicit record of an event arriving behind the committed watermark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_ts: datetime
    watermark_ts: datetime
    exchange: str
    symbol: str
    collector_session_id: str | None = None
    payload_sha256: str = Field(..., min_length=64, max_length=64)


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
    ) -> None:
        if max_reorder_buffer_events < 1:
            raise ValueError("max_reorder_buffer_events must be >= 1.")
        if max_reorder_window_ms < 0:
            raise ValueError("max_reorder_window_ms must be >= 0.")
        self._availability_mode = availability_mode
        self._max_reorder_buffer_events = max_reorder_buffer_events
        self._max_reorder_window_ms = max_reorder_window_ms

        self._heap: list[_HeapEntry] = []
        self._last_watermark_ts: datetime | None = None
        self._late_records: list[LateEventRecord] = []
        self._ambiguity_records: list[AmbiguityRecord] = []
        self._seen_ambiguity_keys: set[tuple[str, datetime, tuple[str, ...]]] = set()

        # Per-session emitted bounds for arrival_time contradiction detection:
        # session_id -> (max_seq, ts_at_max_seq, mono_at_max_seq)
        self._session_emitted: dict[str, tuple[int, datetime, int | None]] = {}
        # Active buffered sequence points per session:
        # session_id -> list of (capture_sequence, effective_ts, capture_monotonic_ns)
        self._session_buffered: dict[str, list[tuple[int, datetime, int | None]]] = defaultdict(
            list
        )
        # Track active events by timestamp for deterministic ambiguity detection.
        self._ts_sessions: dict[datetime, set[str]] = defaultdict(set)
        self._ts_hashes: dict[datetime, list[str]] = defaultdict(list)

    @property
    def availability_mode(self) -> AvailabilityMode:
        return self._availability_mode

    @property
    def pending_count(self) -> int:
        return len(self._heap)

    @property
    def late_dropped_events(self) -> int:
        return len(self._late_records)

    @property
    def late_event_records(self) -> tuple[LateEventRecord, ...]:
        return tuple(self._late_records)

    @property
    def last_watermark_ts(self) -> datetime | None:
        return self._last_watermark_ts

    def ambiguous_ordering_events(self) -> tuple[AmbiguityRecord, ...]:
        """Return all recorded ambiguous timestamp ties in discovery order."""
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

    def _record_ambiguity_if_needed(self, envelope: ScheduledEnvelope) -> None:
        ts = envelope.effective_ts
        ev = envelope.event
        if self._availability_mode == "arrival_time":
            session_key = ev.collector_session_id or ""
            sessions = self._ts_sessions[ts]
            hashes = self._ts_hashes[ts]
            sessions.add(session_key)
            hashes.append(envelope.payload_sha256)
            if len(sessions) > 1:
                sorted_sessions = tuple(sorted(sessions))
                dedup_key = ("CROSS_SESSION_TIMESTAMP_TIE", ts, sorted_sessions)
                if dedup_key not in self._seen_ambiguity_keys:
                    self._seen_ambiguity_keys.add(dedup_key)
                    self._ambiguity_records.append(
                        AmbiguityRecord(
                            reason="CROSS_SESSION_TIMESTAMP_TIE",
                            effective_ts=ts,
                            sessions=sorted_sessions,
                            tie_break_key="session_id_and_payload_sha256",
                            payload_hashes=tuple(sorted(hashes)),
                        )
                    )
        else:
            # exchange_time mode: tie across distinct venues or missing sequence_id
            venue_key = f"{ev.exchange}:{ev.symbol}"
            venues = self._ts_sessions[ts]
            hashes = self._ts_hashes[ts]
            venues.add(venue_key)
            hashes.append(envelope.payload_sha256)
            if len(hashes) > 1 and (len(venues) > 1 or ev.sequence_id is None):
                sorted_venues = tuple(sorted(venues))
                dedup_key = ("EXCHANGE_TIME_TIE", ts, sorted_venues)
                if dedup_key not in self._seen_ambiguity_keys:
                    self._seen_ambiguity_keys.add(dedup_key)
                    self._ambiguity_records.append(
                        AmbiguityRecord(
                            reason="EXCHANGE_TIME_TIE",
                            effective_ts=ts,
                            sessions=sorted_venues,
                            tie_break_key="exchange_symbol_sequence_and_payload_sha256",
                            payload_hashes=tuple(sorted(hashes)),
                        )
                    )

    def _on_emit(self, envelope: ScheduledEnvelope) -> None:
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
                envelope.effective_ts,
                ev.capture_monotonic_ns,
            )
        buffered = self._session_buffered.get(session_id)
        if buffered:
            try:
                buffered.remove((seq, envelope.effective_ts, ev.capture_monotonic_ns))
            except ValueError:
                pass
            if not buffered:
                del self._session_buffered[session_id]

    def push(self, envelope: ScheduledEnvelope) -> bool:
        """Push an envelope into the bounded scheduler buffer.

        Returns ``False`` if the event is late (behind the committed watermark) and
        explicitly recorded in ``late_event_records``. Returns ``True`` if queued.
        """
        effective_ts = resolve_effective_timestamp(envelope.event, self._availability_mode)
        if envelope.effective_ts != effective_ts:
            envelope = envelope.model_copy(update={"effective_ts": effective_ts})

        if self._last_watermark_ts is not None and envelope.effective_ts < self._last_watermark_ts:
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
            return False

        if len(self._heap) >= self._max_reorder_buffer_events:
            raise ReplayLimitExceededError(
                f"REORDER_BUFFER_LIMIT_EXCEEDED: buffer capacity "
                f"{self._max_reorder_buffer_events} exceeded."
            )

        self._validate_session_order(envelope)
        self._record_ambiguity_if_needed(envelope)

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
        """Advance watermark and pop all buffered events at or before ``watermark - window``."""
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
        return ready

    def pop_next(self) -> ScheduledEnvelope | None:
        """Pop and return the single earliest buffered envelope, or ``None`` if empty."""
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        self._on_emit(entry.envelope)
        return entry.envelope

    def drain(self) -> list[ScheduledEnvelope]:
        """Drain and return all remaining buffered envelopes in canonical order."""
        out: list[ScheduledEnvelope] = []
        while self._heap:
            entry = heapq.heappop(self._heap)
            self._on_emit(entry.envelope)
            out.append(entry.envelope)
        return out


__all__ = [
    "AmbiguityReason",
    "AmbiguityRecord",
    "EventScheduler",
    "LateEventRecord",
]
