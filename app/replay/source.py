"""Verified historical dataset source wrapper over Milestone 10.1 store (Milestone 10.2a).

Guarantees:
- Calls ``HistoricalDatasetStore.verify_integrity()`` before yielding any event.
- Validates optional ``expected_manifest_sha256`` before streaming.
- Reads ordinary ``.jsonl.gz`` partitions sequentially only (no random gzip seek claims).
- Tracks exact ``partition_relative_path``, ``logical_line_index``, and ``source_ordinal``.
- Enforces ``max_event_bytes`` and ``max_active_symbols`` from ``ReplayLimits``.
- Never silently skips malformed, corrupt, oversized, or timestamp-missing records.

HistoricalDatasetStore.stream_events() reuse check (Milestone 10.2a.1):
- ``HistoricalDatasetStore.stream_events()`` yields ``HistoricalEvent`` objects only and
  does not expose ``partition_relative_path`` or ``logical_line_index`` (required by
  ``ScheduledEnvelope`` and future checkpoint logical cursors).
- Milestone 10.1 files are intentionally left unmodified. ``HistoricalDatasetSource``
  reuses ``verify_integrity()``, ``_safe_dataset_dir()``, ``_safe_partition_path()``,
  ``parse_strict_historical_json()``, ``validate_event_dict()``, and
  ``compute_event_payload_sha256()`` directly while keeping the thin per-partition
  sequential read loop here for exact cursor provenance.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.historical.exceptions import (
    DatasetIntegrityError,
    DatasetLimitExceededError,
)
from app.historical.models import (
    AvailabilityMode,
    DatasetManifest,
    FidelityTier,
    HistoricalEvent,
    compute_event_payload_sha256,
)
from app.historical.store import HistoricalDatasetStore
from app.historical.validation import (
    parse_strict_historical_json,
    validate_event_dict,
)
from app.replay.config import (
    SUPPORTED_REPLAY_FIDELITY_TIERS,
    ReplayLimits,
)
from app.replay.exceptions import (
    ReplayConfigError,
    ReplayLimitExceededError,
)


class ScheduledEnvelope(BaseModel):
    """Immutable replay envelope pairing a validated event with cursor provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event: HistoricalEvent
    effective_ts: datetime
    payload_sha256: str = Field(..., min_length=64, max_length=64)
    partition_relative_path: str = Field(..., min_length=1)
    logical_line_index: int = Field(..., ge=0)
    source_ordinal: int = Field(..., ge=0)


def resolve_effective_timestamp(
    event: HistoricalEvent,
    availability_mode: AvailabilityMode,
) -> datetime:
    """Resolve the explicit event timestamp for ``availability_mode``.

    Never falls back to ``max(exchange_timestamp_utc, ingestion_timestamp_utc)``.
    Raises ``DatasetIntegrityError`` with an explicit code when missing.
    """
    if availability_mode == "arrival_time":
        if event.ingestion_timestamp_utc is None:
            raise DatasetIntegrityError(
                f"MISSING_INGESTION_TIMESTAMP: event ({event.exchange} {event.symbol}) "
                "lacks ingestion_timestamp_utc required for 'arrival_time' replay."
            )
        return event.ingestion_timestamp_utc

    if event.exchange_timestamp_utc is None:
        raise DatasetIntegrityError(
            f"MISSING_EXCHANGE_TIMESTAMP: event ({event.exchange} {event.symbol}) "
            "lacks exchange_timestamp_utc required for 'exchange_time' replay."
        )
    return event.exchange_timestamp_utc


class HistoricalDatasetSource:
    """Integrity-gated sequential streaming reader over a Milestone 10.1 dataset."""

    def __init__(
        self,
        dataset_root: str | Path,
        dataset_id: str,
        *,
        expected_manifest_sha256: str | None = None,
        availability_mode: AvailabilityMode = "arrival_time",
        limits: ReplayLimits | None = None,
        allowed_fidelity_tiers: tuple[FidelityTier, ...] = SUPPORTED_REPLAY_FIDELITY_TIERS,
    ) -> None:
        self._store = HistoricalDatasetStore(dataset_root)
        self._dataset_id = dataset_id
        self._expected_manifest_sha256 = expected_manifest_sha256
        self._availability_mode = availability_mode
        self._limits = limits if limits is not None else ReplayLimits()
        self._allowed_fidelity_tiers = allowed_fidelity_tiers
        self._verified_manifest: DatasetManifest | None = None

    @property
    def dataset_id(self) -> str:
        return self._dataset_id

    @property
    def availability_mode(self) -> AvailabilityMode:
        return self._availability_mode

    @property
    def limits(self) -> ReplayLimits:
        return self._limits

    @property
    def manifest(self) -> DatasetManifest | None:
        return self._verified_manifest

    def verify(self) -> DatasetManifest:
        """Verify manifest hash, partition integrity, and fidelity compatibility."""
        manifest = self._store.verify_integrity(self._dataset_id)
        if (
            self._expected_manifest_sha256 is not None
            and manifest.manifest_sha256 != self._expected_manifest_sha256
        ):
            raise DatasetIntegrityError(
                f"MANIFEST_CHECKSUM_MISMATCH: expected '{self._expected_manifest_sha256}', "
                f"got '{manifest.manifest_sha256}'."
            )
        if manifest.fidelity_tier not in self._allowed_fidelity_tiers:
            raise ReplayConfigError(
                f"UNSUPPORTED_FIDELITY_TIER: dataset '{self._dataset_id}' has tier "
                f"'{manifest.fidelity_tier}', allowed: {self._allowed_fidelity_tiers}."
            )
        self._verified_manifest = manifest
        return manifest

    def verify_and_stream(
        self,
        *,
        exchange: str | None = None,
        symbol: str | None = None,
    ) -> Iterator[ScheduledEnvelope]:
        """Verify full dataset integrity, then yield envelopes sequentially from gzip JSONL."""
        manifest = self.verify()
        base_dir = self._store._safe_dataset_dir(self._dataset_id)
        norm_ex = exchange.lower() if exchange is not None else None
        norm_sym = symbol.upper() if symbol is not None else None
        seen_symbols: set[tuple[str, str]] = set()
        source_ordinal = 0

        for part in manifest.partitions:
            if norm_ex is not None and part.exchange != norm_ex:
                continue
            if norm_sym is not None and part.symbol != norm_sym:
                continue

            pair = (part.exchange, part.symbol)
            if pair not in seen_symbols:
                if len(seen_symbols) >= self._limits.max_active_symbols:
                    raise ReplayLimitExceededError(
                        f"MAX_ACTIVE_SYMBOLS_EXCEEDED: limit {self._limits.max_active_symbols} "
                        "exceeded."
                    )
                seen_symbols.add(pair)

            part_path = self._store._safe_partition_path(base_dir, part.relative_path)
            logical_line_index = 0
            try:
                with gzip.open(part_path, "rb") as gz:
                    while True:
                        raw_line = gz.readline(self._limits.max_event_bytes + 1)
                        if not raw_line:
                            break
                        if len(raw_line) > self._limits.max_event_bytes:
                            raise ReplayLimitExceededError(
                                f"EVENT_TOO_LARGE: event in '{part.relative_path}' at line "
                                f"{logical_line_index} exceeds {self._limits.max_event_bytes} bytes."
                            )
                        text = raw_line.decode("utf-8").strip()
                        if not text:
                            logical_line_index += 1
                            continue
                        parsed = parse_strict_historical_json(text)
                        if not isinstance(parsed, dict):
                            raise DatasetIntegrityError(
                                f"MALFORMED_RECORD: expected JSON object in "
                                f"'{part.relative_path}' at line {logical_line_index}."
                            )
                        event = validate_event_dict(parsed, expected_tier=manifest.fidelity_tier)
                        effective_ts = resolve_effective_timestamp(event, self._availability_mode)
                        payload_sha256 = compute_event_payload_sha256(event)
                        yield ScheduledEnvelope(
                            event=event,
                            effective_ts=effective_ts,
                            payload_sha256=payload_sha256,
                            partition_relative_path=part.relative_path,
                            logical_line_index=logical_line_index,
                            source_ordinal=source_ordinal,
                        )
                        logical_line_index += 1
                        source_ordinal += 1
            except DatasetLimitExceededError as exc:
                raise ReplayLimitExceededError(str(exc)) from exc
            except (OSError, EOFError, UnicodeDecodeError) as exc:
                raise DatasetIntegrityError(
                    f"CORRUPTED_PARTITION: failed streaming '{part.relative_path}' ({exc})."
                ) from exc

    def verify_and_stream_merged(
        self,
        *,
        exchanges: tuple[str, ...] = (),
        symbols: tuple[str, ...] = (),
        max_tracked_sessions: int = 1_000,
    ) -> Iterator[ScheduledEnvelope]:
        """Bounded k-way chronological merge across matching gzip JSONL partitions.

        Memory complexity:
            ``O(max_open_partitions + max_active_symbols + max_tracked_sessions)``.
            Holds at most one head envelope per matching partition; never loads full
            partitions or the entire dataset. Rejects partition counts exceeding
            ``limits.max_open_partitions`` explicitly with ``ReplayLimitExceededError``.

        Same-session ordering contract (``arrival_time`` mode):
            Within one ``collector_session_id``, ``capture_sequence`` (and
            ``capture_monotonic_ns`` when present) is checked against both active
            heap heads and emitted session bounds. Any timestamp/sequence or
            monotonic/sequence contradiction raises ``OrderingContradictionError``
            immediately rather than silently reordering events. Capture sequences
            are NEVER compared across distinct collector sessions.
        """
        import heapq

        from app.replay.exceptions import OrderingContradictionError

        manifest = self.verify()
        base_dir = self._store._safe_dataset_dir(self._dataset_id)
        ex_filter = {e.lower() for e in exchanges} if exchanges else None
        sym_filter = {s.upper() for s in symbols} if symbols else None

        matching = [
            part
            for part in manifest.partitions
            if (ex_filter is None or part.exchange.lower() in ex_filter)
            and (sym_filter is None or part.symbol.upper() in sym_filter)
        ]

        if len(matching) > self._limits.max_open_partitions:
            raise ReplayLimitExceededError(
                f"MAX_OPEN_PARTITIONS_EXCEEDED: {len(matching)} matching partitions "
                f"exceeds configured max_open_partitions={self._limits.max_open_partitions}."
            )

        seen_pairs: set[tuple[str, str]] = set()
        for part in matching:
            pair = (part.exchange, part.symbol)
            if pair not in seen_pairs:
                if len(seen_pairs) >= self._limits.max_active_symbols:
                    raise ReplayLimitExceededError(
                        f"MAX_ACTIVE_SYMBOLS_EXCEEDED: limit {self._limits.max_active_symbols} "
                        "exceeded."
                    )
                seen_pairs.add(pair)

        def _iter_partition(part) -> Iterator[ScheduledEnvelope]:
            part_path = self._store._safe_partition_path(base_dir, part.relative_path)
            line_idx = 0
            try:
                with gzip.open(part_path, "rb") as gz:
                    while True:
                        raw_line = gz.readline(self._limits.max_event_bytes + 1)
                        if not raw_line:
                            break
                        if len(raw_line) > self._limits.max_event_bytes:
                            raise ReplayLimitExceededError(
                                f"EVENT_TOO_LARGE: event in '{part.relative_path}' at line "
                                f"{line_idx} exceeds {self._limits.max_event_bytes} bytes."
                            )
                        text = raw_line.decode("utf-8").strip()
                        if not text:
                            line_idx += 1
                            continue
                        parsed = parse_strict_historical_json(text)
                        if not isinstance(parsed, dict):
                            raise DatasetIntegrityError(
                                f"MALFORMED_RECORD: expected JSON object in "
                                f"'{part.relative_path}' at line {line_idx}."
                            )
                        event = validate_event_dict(parsed, expected_tier=manifest.fidelity_tier)
                        effective_ts = resolve_effective_timestamp(event, self._availability_mode)
                        payload_sha256 = compute_event_payload_sha256(event)
                        yield ScheduledEnvelope(
                            event=event,
                            effective_ts=effective_ts,
                            payload_sha256=payload_sha256,
                            partition_relative_path=part.relative_path,
                            logical_line_index=line_idx,
                            source_ordinal=0,
                        )
                        line_idx += 1
            except DatasetLimitExceededError as exc:
                raise ReplayLimitExceededError(str(exc)) from exc
            except (OSError, EOFError, UnicodeDecodeError) as exc:
                raise DatasetIntegrityError(
                    f"CORRUPTED_PARTITION: failed streaming '{part.relative_path}' ({exc})."
                ) from exc

        def _merge_key(env: ScheduledEnvelope) -> tuple[object, ...]:
            ev = env.event
            if self._availability_mode == "arrival_time":
                session_id = ev.collector_session_id or ""
                seq_rank = (0, ev.capture_sequence) if ev.capture_sequence is not None else (1, 0)
                mono_rank = (
                    (0, ev.capture_monotonic_ns) if ev.capture_monotonic_ns is not None else (1, 0)
                )
                # session_id precedes seq_rank so sequences are NEVER compared across sessions.
                return (env.effective_ts, session_id, seq_rank, mono_rank, env.payload_sha256)
            seq_rank = (0, ev.sequence_id) if ev.sequence_id is not None else (1, 0)
            return (env.effective_ts, ev.exchange, ev.symbol, seq_rank, env.payload_sha256)

        emitted_session_bounds: dict[str, tuple[int, datetime, int | None]] = {}

        def _check_pair(
            sid: str,
            seq_a: int,
            ts_a: datetime,
            mono_a: int | None,
            seq_b: int,
            ts_b: datetime,
            mono_b: int | None,
        ) -> None:
            if (seq_a < seq_b and ts_a > ts_b) or (seq_a > seq_b and ts_a < ts_b):
                raise OrderingContradictionError(
                    f"TIMESTAMP_SEQUENCE_CONTRADICTION: session '{sid}' seq {seq_a} "
                    f"({ts_a.isoformat()}) contradicts seq {seq_b} ({ts_b.isoformat()})."
                )
            if mono_a is not None and mono_b is not None:
                if (seq_a < seq_b and mono_a > mono_b) or (seq_a > seq_b and mono_a < mono_b):
                    raise OrderingContradictionError(
                        f"MONOTONIC_SEQUENCE_CONTRADICTION: session '{sid}' seq {seq_a} "
                        f"monotonic_ns={mono_a} contradicts seq {seq_b} monotonic_ns={mono_b}."
                    )

        def _validate_arrival_contradiction(
            env: ScheduledEnvelope,
            heap_entries: list[tuple[tuple[object, ...], int, ScheduledEnvelope]],
        ) -> None:
            if self._availability_mode != "arrival_time":
                return
            ev = env.event
            sid = ev.collector_session_id
            seq = ev.capture_sequence
            if sid is None or seq is None:
                return
            if sid not in emitted_session_bounds and len(emitted_session_bounds) >= max_tracked_sessions:
                raise ReplayLimitExceededError(
                    f"TRACKED_SESSIONS_LIMIT_EXCEEDED: tracked collector session capacity "
                    f"{max_tracked_sessions} exceeded during merge."
                )
            prev = emitted_session_bounds.get(sid)
            if prev is not None:
                _check_pair(sid, seq, env.effective_ts, ev.capture_monotonic_ns, prev[0], prev[1], prev[2])
            for _, _, other_env in heap_entries:
                oe = other_env.event
                if oe.collector_session_id == sid and oe.capture_sequence is not None:
                    _check_pair(
                        sid,
                        seq,
                        env.effective_ts,
                        ev.capture_monotonic_ns,
                        oe.capture_sequence,
                        other_env.effective_ts,
                        oe.capture_monotonic_ns,
                    )

        iterators = [_iter_partition(part) for part in matching]
        heap: list[tuple[tuple[object, ...], int, ScheduledEnvelope]] = []
        for idx, it in enumerate(iterators):
            first = next(it, None)
            if first is not None:
                _validate_arrival_contradiction(first, heap)
                heapq.heappush(heap, (_merge_key(first), idx, first))

        global_ordinal = 0
        while heap:
            _, idx, env = heapq.heappop(heap)
            ev = env.event
            if (
                self._availability_mode == "arrival_time"
                and ev.collector_session_id is not None
                and ev.capture_sequence is not None
            ):
                sid = ev.collector_session_id
                prev = emitted_session_bounds.get(sid)
                if prev is not None:
                    _check_pair(sid, ev.capture_sequence, env.effective_ts, ev.capture_monotonic_ns, prev[0], prev[1], prev[2])
                if prev is None or ev.capture_sequence >= prev[0]:
                    emitted_session_bounds[sid] = (
                        ev.capture_sequence,
                        env.effective_ts,
                        ev.capture_monotonic_ns,
                    )
            yield env.model_copy(update={"source_ordinal": global_ordinal})
            global_ordinal += 1
            nxt = next(iterators[idx], None)
            if nxt is not None:
                _validate_arrival_contradiction(nxt, heap)
                heapq.heappush(heap, (_merge_key(nxt), idx, nxt))


__all__ = [
    "HistoricalDatasetSource",
    "ScheduledEnvelope",
    "resolve_effective_timestamp",
]
