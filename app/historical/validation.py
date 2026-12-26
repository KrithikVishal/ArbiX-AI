"""Strict validation, ordering, duplicate/conflict, gap, and skew checks (Milestone 10.1).

Key guarantees:
- Explicit ``arrival_time`` vs ``exchange_time`` ordering (never ``max(ex_ts, ing_ts)``).
- ``capture_sequence`` is authoritative ONLY within a single ``collector_session_id``.
- Overlapping collector sessions emit explicit ``OverlappingSessionWarning`` diagnostics.
- Conflicting duplicate events halt in ``strict`` mode, or quarantine BOTH conflicting
  events in ``research_quarantine`` mode (never silently selects one).
- Bounded in-memory processing: ``max_reorder_buffer_events`` and ``max_active_symbols``
  are actively enforced before unbounded accumulation occurs. (External merge-sort is
  not performed; datasets exceeding ``max_reorder_buffer_events`` are explicitly rejected.)
- Fidelity-aware sequence-gap semantics:
  - ``orderbook_l2_snapshot``: NEVER infers incremental sequence gaps from snapshots.
  - ``orderbook_l2_incremental``: validates ``prev_final_update_id`` and contiguous
    update IDs; flags missing baseline snapshot as an invalid reconstruction state.
  - ``trade_replay``: validates contiguous ``sequence_id`` when provided.
- ``stale_book_count`` is ``None`` with ``stale_book_check_status='unavailable'`` during
  offline import (never reports a misleading zero for an unperformed check).
"""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from typing import Any, Iterable

from pydantic import ValidationError

from app.historical.exceptions import DatasetIntegrityError, DatasetLimitExceededError
from app.historical.models import (
    DEFAULT_MAX_ACTIVE_SYMBOLS,
    DEFAULT_MAX_EXCHANGE_SKEW_SECONDS,
    DEFAULT_MAX_REORDER_BUFFER_EVENTS,
    AvailabilityMode,
    CandleRecord,
    ClockSkewRecord,
    ConflictRecord,
    DataQualityReport,
    FidelityTier,
    HistoricalEvent,
    HistoricalOrderBookSnapshotEvent,
    IncrementalOrderBookDeltaEvent,
    OverlappingSessionWarning,
    SequenceGapRecord,
    SkewPolicy,
    TradeRecord,
    ValidationMode,
    compute_event_payload_sha256,
    validate_dataset_id,
)

_TIER_TO_EVENT_TYPE: dict[FidelityTier, str] = {
    "ohlcv_approx": "candle",
    "trade_replay": "trade",
    "orderbook_l2_snapshot": "orderbook_snapshot",
    "orderbook_l2_incremental": "orderbook_delta",
}

_EVENT_CLASS_BY_TYPE = {
    "candle": CandleRecord,
    "trade": TradeRecord,
    "orderbook_snapshot": HistoricalOrderBookSnapshotEvent,
    "orderbook_delta": IncrementalOrderBookDeltaEvent,
}


def _reject_non_finite(token: str) -> Any:
    raise DatasetIntegrityError(
        f"NON_FINITE_NUMBER: JSON constant '{token}' is not permitted."
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DatasetIntegrityError(
                f"DUPLICATE_JSON_KEY: duplicate JSON key '{key}' is not permitted."
            )
        out[key] = value
    return out


def parse_strict_historical_json(raw_text: str) -> Any:
    """Parse JSON strictly rejecting duplicate keys, NaN, and Infinity."""
    try:
        return json.loads(
            raw_text,
            parse_float=Decimal,
            parse_constant=_reject_non_finite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except DatasetIntegrityError:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise DatasetIntegrityError(f"INVALID_JSON: malformed JSON record ({exc}).") from exc


def validate_event_dict(
    raw: dict[str, Any],
    *,
    expected_tier: FidelityTier,
) -> HistoricalEvent:
    """Validate one raw dict into the exact model matching ``expected_tier``."""
    expected_type = _TIER_TO_EVENT_TYPE[expected_tier]
    raw_type = raw.get("event_type", expected_type)
    if raw_type != expected_type:
        raise DatasetIntegrityError(
            f"FIDELITY_TIER_MISMATCH: tier '{expected_tier}' expects event_type "
            f"'{expected_type}', got '{raw_type}'."
        )
    model_cls = _EVENT_CLASS_BY_TYPE[expected_type]
    try:
        return model_cls.model_validate(raw)  # type: ignore[return-value]
    except ValidationError as exc:
        msg = str(exc)
        if "Crossed order book" in msg:
            raise DatasetIntegrityError(f"CROSSED_ORDER_BOOK: {msg}") from exc
        raise DatasetIntegrityError(f"SCHEMA_INVALID: {msg}") from exc


def event_effective_timestamp(
    event: HistoricalEvent,
    availability_mode: AvailabilityMode,
) -> datetime:
    """Return the authoritative UTC timestamp for the chosen availability mode.

    Never uses ``max(exchange_timestamp, ingestion_timestamp)``.
    """
    if availability_mode == "arrival_time":
        if event.ingestion_timestamp_utc is None:
            raise DatasetIntegrityError(
                f"MISSING_INGESTION_TIMESTAMP: event for {event.exchange} {event.symbol} "
                "lacks ingestion_timestamp_utc required by 'arrival_time' mode."
            )
        return event.ingestion_timestamp_utc
    if availability_mode == "exchange_time":
        if event.exchange_timestamp_utc is None:
            raise DatasetIntegrityError(
                f"MISSING_EXCHANGE_TIMESTAMP: event for {event.exchange} {event.symbol} "
                "lacks exchange_timestamp_utc required by 'exchange_time' mode."
            )
        return event.exchange_timestamp_utc
    raise DatasetIntegrityError(f"INVALID_AVAILABILITY_MODE: {availability_mode!r}.")


def event_identity_key(
    event: HistoricalEvent,
    availability_mode: AvailabilityMode,
) -> str:
    """Compute canonical identity key for duplicate vs. conflict detection."""
    if isinstance(event, TradeRecord):
        if event.trade_id is not None:
            return f"trade|{event.exchange}|{event.symbol}|{event.trade_id}"
        ts = event_effective_timestamp(event, availability_mode).isoformat()
        return f"trade|{event.exchange}|{event.symbol}|{ts}|{event.price}|{event.quantity}|{event.side}"
    if isinstance(event, CandleRecord):
        return (
            f"candle|{event.exchange}|{event.symbol}|{event.timeframe}|"
            f"{event.open_time_utc.isoformat()}"
        )
    if isinstance(event, IncrementalOrderBookDeltaEvent):
        return (
            f"delta|{event.exchange}|{event.symbol}|"
            f"{event.first_update_id}|{event.final_update_id}"
        )
    # HistoricalOrderBookSnapshotEvent
    ts = event_effective_timestamp(event, availability_mode).isoformat()
    seq = str(event.sequence_id) if event.sequence_id is not None else "none"
    return f"snap|{event.exchange}|{event.symbol}|{ts}|{seq}"


def event_sort_key(
    event: HistoricalEvent,
    availability_mode: AvailabilityMode,
    payload_sha256: str,
) -> tuple[Any, ...]:
    """Canonical deterministic ordering key per availability mode.

    ``capture_sequence`` is only meaningful within a single ``collector_session_id``;
    it is never used to compare two different sessions.
    """
    eff_ts = event_effective_timestamp(event, availability_mode)
    if availability_mode == "arrival_time":
        return (
            eff_ts,
            event.collector_session_id or "",
            event.capture_sequence if event.capture_sequence is not None else 0,
            event.exchange,
            event.symbol,
            payload_sha256,
        )
    return (
        eff_ts,
        event.exchange,
        event.symbol,
        event.sequence_id if event.sequence_id is not None else -1,
        payload_sha256,
    )


def _detect_overlapping_sessions(
    session_bounds: dict[str, tuple[datetime, datetime]],
) -> tuple[OverlappingSessionWarning, ...]:
    names = sorted(session_bounds.keys())
    warnings: list[OverlappingSessionWarning] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            a_start, a_end = session_bounds[a]
            b_start, b_end = session_bounds[b]
            ov_start = max(a_start, b_start)
            ov_end = min(a_end, b_end)
            if ov_start <= ov_end:
                warnings.append(
                    OverlappingSessionWarning(
                        session_a=a,
                        session_b=b,
                        overlap_start_utc=ov_start,
                        overlap_end_utc=ov_end,
                    )
                )
    return tuple(warnings)


def validate_and_order_events(
    raw_events: Iterable[dict[str, Any]],
    *,
    dataset_id: str,
    fidelity_tier: FidelityTier,
    availability_mode: AvailabilityMode = "arrival_time",
    validation_mode: ValidationMode = "strict",
    skew_policy: SkewPolicy = "reject",
    max_skew_seconds: Decimal = DEFAULT_MAX_EXCHANGE_SKEW_SECONDS,
    max_reorder_buffer_events: int = DEFAULT_MAX_REORDER_BUFFER_EVENTS,
    max_active_symbols: int = DEFAULT_MAX_ACTIVE_SYMBOLS,
) -> tuple[list[tuple[HistoricalEvent, str]], DataQualityReport]:
    """Validate, deduplicate, detect conflicts/gaps/skews, and canonically order events.

    Enforces ``max_reorder_buffer_events`` as a hard upper bound on retained in-memory
    events prior to sorting; datasets exceeding this bound raise
    ``DatasetLimitExceededError`` rather than growing memory without limit.
    """
    try:
        validate_dataset_id(dataset_id)
    except ValueError as exc:
        raise DatasetIntegrityError(f"INVALID_DATASET_ID: {exc}") from exc

    if max_reorder_buffer_events <= 0 or max_active_symbols <= 0:
        raise DatasetIntegrityError("INVALID_LIMITS: buffer and symbol limits must be positive.")

    total_input = 0
    rejected = 0
    duplicates = 0
    conflicts_count = 0
    quarantined = 0
    out_of_order = 0
    crossed_books = 0
    missing_ts = 0
    malformed = 0

    conflicts: list[ConflictRecord] = []
    sequence_gaps: list[SequenceGapRecord] = []
    clock_skews: list[ClockSkewRecord] = []
    notes: list[str] = [
        "Stale-book validation against a reference clock is unavailable during offline import."
    ]

    seen_by_identity: dict[str, tuple[HistoricalEvent, str]] = {}
    quarantined_identities: set[str] = set()
    active_symbols: set[tuple[str, str]] = set()
    session_bounds: dict[str, tuple[datetime, datetime]] = {}
    last_session_seq: dict[str, int] = {}
    last_session_mono: dict[str, int] = {}
    last_eff_ts_by_key: dict[tuple[str, str], datetime] = {}

    for raw in raw_events:
        total_input += 1
        if not isinstance(raw, dict):
            malformed += 1
            if validation_mode == "strict":
                raise DatasetIntegrityError(
                    f"MALFORMED_RECORD: record #{total_input} must be a JSON object."
                )
            rejected += 1
            continue

        try:
            event = validate_event_dict(raw, expected_tier=fidelity_tier)
        except DatasetIntegrityError as exc:
            msg = str(exc)
            if "CROSSED_ORDER_BOOK" in msg:
                crossed_books += 1
            else:
                malformed += 1
            if validation_mode == "strict":
                raise
            rejected += 1
            continue

        try:
            eff_ts = event_effective_timestamp(event, availability_mode)
        except DatasetIntegrityError:
            missing_ts += 1
            if validation_mode == "strict":
                raise
            rejected += 1
            continue

        pair_key = (event.exchange, event.symbol)
        if pair_key not in active_symbols:
            if len(active_symbols) >= max_active_symbols:
                raise DatasetLimitExceededError(
                    f"MAX_ACTIVE_SYMBOLS_EXCEEDED: exceeded limit of {max_active_symbols} "
                    f"(adding {event.exchange} {event.symbol})."
                )
            active_symbols.add(pair_key)

        # Clock-skew check when both exchange and ingestion timestamps are present.
        if event.exchange_timestamp_utc is not None and event.ingestion_timestamp_utc is not None:
            delta_s = Decimal(
                str((event.exchange_timestamp_utc - event.ingestion_timestamp_utc).total_seconds())
            )
            if abs(delta_s) > max_skew_seconds:
                direction = "exchange_ahead" if delta_s > 0 else "exchange_behind"
                clock_skews.append(
                    ClockSkewRecord(
                        exchange=event.exchange,
                        symbol=event.symbol,
                        exchange_timestamp_utc=event.exchange_timestamp_utc,
                        ingestion_timestamp_utc=event.ingestion_timestamp_utc,
                        skew_seconds=abs(delta_s),
                        direction=direction,
                    )
                )
                if skew_policy == "reject" and validation_mode == "strict":
                    raise DatasetIntegrityError(
                        f"EXCESSIVE_CLOCK_SKEW: {event.exchange} {event.symbol} skew "
                        f"{abs(delta_s)}s exceeds limit {max_skew_seconds}s ({direction})."
                    )

        # Collector session bounds & intra-session monotonic validation.
        if event.collector_session_id is not None:
            sid = event.collector_session_id
            ing_ts = event.ingestion_timestamp_utc or eff_ts
            prev_bounds = session_bounds.get(sid)
            if prev_bounds is None:
                session_bounds[sid] = (ing_ts, ing_ts)
            else:
                session_bounds[sid] = (min(prev_bounds[0], ing_ts), max(prev_bounds[1], ing_ts))

            if event.capture_sequence is not None:
                prev_seq = last_session_seq.get(sid)
                if prev_seq is not None and event.capture_sequence <= prev_seq:
                    out_of_order += 1
                    if validation_mode == "strict":
                        raise DatasetIntegrityError(
                            f"NON_MONOTONIC_CAPTURE_SEQUENCE: session '{sid}' saw "
                            f"{event.capture_sequence} after {prev_seq}."
                        )
                last_session_seq[sid] = max(prev_seq or 0, event.capture_sequence)

            if event.capture_monotonic_ns is not None:
                prev_mono = last_session_mono.get(sid)
                if prev_mono is not None and event.capture_monotonic_ns < prev_mono:
                    out_of_order += 1
                    if validation_mode == "strict":
                        raise DatasetIntegrityError(
                            f"NON_MONOTONIC_CAPTURE_OFFSET: session '{sid}' saw "
                            f"{event.capture_monotonic_ns}ns after {prev_mono}ns."
                        )
                last_session_mono[sid] = max(prev_mono or 0, event.capture_monotonic_ns)

        prev_eff = last_eff_ts_by_key.get(pair_key)
        if prev_eff is not None and eff_ts < prev_eff:
            out_of_order += 1
        last_eff_ts_by_key[pair_key] = max(prev_eff, eff_ts) if prev_eff is not None else eff_ts

        # Identity, exact duplicate, and conflicting payload handling.
        digest = compute_event_payload_sha256(event)
        ident = event_identity_key(event, availability_mode)

        if ident in quarantined_identities:
            quarantined += 1
            continue

        existing = seen_by_identity.get(ident)
        if existing is not None:
            existing_event, existing_digest = existing
            if existing_digest == digest:
                duplicates += 1
                if isinstance(event, IncrementalOrderBookDeltaEvent):
                    prev_ts = event_effective_timestamp(existing_event, availability_mode)
                    expected_next = event.final_update_id + 1
                    sequence_gaps.append(
                        SequenceGapRecord(
                            exchange=event.exchange,
                            symbol=event.symbol,
                            expected_sequence_id=expected_next,
                            actual_sequence_id=event.first_update_id,
                            previous_timestamp_utc=prev_ts,
                            current_timestamp_utc=eff_ts,
                        )
                    )
                    notes.append(
                        f"INVALID_RECONSTRUCTION_STATE: {event.exchange} {event.symbol} repeated "
                        f"update interval [{event.first_update_id}, {event.final_update_id}] "
                        "(exact duplicate)."
                    )
                    if validation_mode == "strict":
                        raise DatasetIntegrityError(
                            f"DUPLICATE_EVENT / INVALID_RECONSTRUCTION_STATE: repeated incremental "
                            f"interval [{event.first_update_id}, {event.final_update_id}] for "
                            f"identity '{ident}' detected in strict mode."
                        )
                    continue
                if validation_mode == "strict":
                    raise DatasetIntegrityError(
                        f"DUPLICATE_EVENT: duplicate identity '{ident}' detected in strict mode."
                    )
                continue
            conflicts_count += 1
            if isinstance(event, IncrementalOrderBookDeltaEvent):
                prev_ts = event_effective_timestamp(existing_event, availability_mode)
                expected_next = event.final_update_id + 1
                sequence_gaps.append(
                    SequenceGapRecord(
                        exchange=event.exchange,
                        symbol=event.symbol,
                        expected_sequence_id=expected_next,
                        actual_sequence_id=event.first_update_id,
                        previous_timestamp_utc=prev_ts,
                        current_timestamp_utc=eff_ts,
                    )
                )
                notes.append(
                    f"INVALID_RECONSTRUCTION_STATE: {event.exchange} {event.symbol} repeated "
                    f"update interval [{event.first_update_id}, {event.final_update_id}] "
                    "(conflicting payload/timestamp)."
                )
            if validation_mode == "strict":
                conflicts.append(
                    ConflictRecord(
                        identity_key=ident,
                        first_payload_sha256=existing_digest,
                        conflicting_payload_sha256=digest,
                        action="rejected",
                    )
                )
                if isinstance(event, IncrementalOrderBookDeltaEvent):
                    raise DatasetIntegrityError(
                        f"CONFLICTING_DUPLICATE_EVENT / INVALID_RECONSTRUCTION_STATE: conflicting "
                        f"repeated incremental interval [{event.first_update_id}, {event.final_update_id}] "
                        f"for identity '{ident}'."
                    )
                raise DatasetIntegrityError(
                    f"CONFLICTING_DUPLICATE_EVENT: identity '{ident}' has conflicting payloads."
                )
            # Explicit research_quarantine: quarantine BOTH events; never silently pick one.
            conflicts.append(
                ConflictRecord(
                    identity_key=ident,
                    first_payload_sha256=existing_digest,
                    conflicting_payload_sha256=digest,
                    action="quarantined_both",
                )
            )
            seen_by_identity.pop(ident, None)
            quarantined_identities.add(ident)
            quarantined += 2
            continue

        if len(seen_by_identity) >= max_reorder_buffer_events:
            raise DatasetLimitExceededError(
                f"MAX_REORDER_BUFFER_EVENTS_EXCEEDED: retained event count exceeded "
                f"limit of {max_reorder_buffer_events}. Split the input dataset or "
                "increase max_reorder_buffer_events explicitly."
            )
        seen_by_identity[ident] = (event, digest)

    # Canonical deterministic ordering.
    ordered = sorted(
        seen_by_identity.values(),
        key=lambda item: event_sort_key(item[0], availability_mode, item[1]),
    )

    # Fidelity- and event-type-aware sequence-gap detection.
    if fidelity_tier == "orderbook_l2_snapshot":
        notes.append(
            "Sequence-gap detection is not inferred for snapshot-only L2 data "
            "(orderbook_l2_snapshot); discrete snapshots do not represent contiguous updates."
        )
    elif fidelity_tier == "orderbook_l2_incremental":
        # Assumed generic sequence semantics (not universal across all exchanges
        # without venue-specific adapters):
        #   - Each delta covers an inclusive update interval [first_update_id, final_update_id].
        #   - If prev_final_update_id is provided, it must equal the previous final_update_id.
        #   - Contiguous continuation requires first_update_id == previous final_update_id + 1.
        #   - Repeated intervals are classified during identity/duplicate/conflict handling above
        #     so diagnostics are never lost before continuity validation runs.
        #   - Any mismatch, gap, overlap, or non-monotonic interval marks the reconstruction
        #     stream INVALID_RECONSTRUCTION_STATE (no synthetic repair).
        notes.append(
            "INVALID_RECONSTRUCTION_STATE: incremental L2 delta stream has no baseline "
            "snapshot attached; deltas alone cannot reconstruct a valid order book."
        )
        notes.append(
            "Incremental L2 sequence check assumes generic inclusive contiguous intervals "
            "(first_update_id == prev_final_update_id + 1); exchange-specific rules may differ."
        )
        last_delta_by_pair: dict[tuple[str, str], tuple[int, int, datetime]] = {}
        invalid_pairs: set[tuple[str, str]] = set()
        for ev, _ in ordered:
            assert isinstance(ev, IncrementalOrderBookDeltaEvent)
            pair_key = (ev.exchange, ev.symbol)
            eff_ts = event_effective_timestamp(ev, availability_mode)
            prev_info = last_delta_by_pair.get(pair_key)
            if prev_info is not None:
                prev_first_id, prev_final_id, prev_ts = prev_info
                expected_next = prev_final_id + 1
                if ev.prev_final_update_id is not None and ev.prev_final_update_id != prev_final_id:
                    invalid_pairs.add(pair_key)
                    sequence_gaps.append(
                        SequenceGapRecord(
                            exchange=ev.exchange,
                            symbol=ev.symbol,
                            expected_sequence_id=prev_final_id,
                            actual_sequence_id=ev.prev_final_update_id,
                            previous_timestamp_utc=prev_ts,
                            current_timestamp_utc=eff_ts,
                        )
                    )
                    notes.append(
                        f"INVALID_RECONSTRUCTION_STATE: {ev.exchange} {ev.symbol} predecessor "
                        f"mismatch (expected prev_final_update_id={prev_final_id}, got {ev.prev_final_update_id})."
                    )
                if ev.first_update_id > expected_next:
                    invalid_pairs.add(pair_key)
                    sequence_gaps.append(
                        SequenceGapRecord(
                            exchange=ev.exchange,
                            symbol=ev.symbol,
                            expected_sequence_id=expected_next,
                            actual_sequence_id=ev.first_update_id,
                            previous_timestamp_utc=prev_ts,
                            current_timestamp_utc=eff_ts,
                        )
                    )
                    notes.append(
                        f"INVALID_RECONSTRUCTION_STATE: {ev.exchange} {ev.symbol} missing update "
                        f"interval (expected first_update_id={expected_next}, got {ev.first_update_id})."
                    )
                elif ev.final_update_id < prev_final_id or ev.first_update_id < prev_first_id:
                    invalid_pairs.add(pair_key)
                    sequence_gaps.append(
                        SequenceGapRecord(
                            exchange=ev.exchange,
                            symbol=ev.symbol,
                            expected_sequence_id=expected_next,
                            actual_sequence_id=ev.first_update_id,
                            previous_timestamp_utc=prev_ts,
                            current_timestamp_utc=eff_ts,
                        )
                    )
                    notes.append(
                        f"INVALID_RECONSTRUCTION_STATE: {ev.exchange} {ev.symbol} non-monotonic "
                        f"update interval [{ev.first_update_id}, {ev.final_update_id}] after "
                        f"[{prev_first_id}, {prev_final_id}]."
                    )
                elif ev.first_update_id <= prev_final_id:
                    invalid_pairs.add(pair_key)
                    sequence_gaps.append(
                        SequenceGapRecord(
                            exchange=ev.exchange,
                            symbol=ev.symbol,
                            expected_sequence_id=expected_next,
                            actual_sequence_id=ev.first_update_id,
                            previous_timestamp_utc=prev_ts,
                            current_timestamp_utc=eff_ts,
                        )
                    )
                    notes.append(
                        f"INVALID_RECONSTRUCTION_STATE: {ev.exchange} {ev.symbol} overlapping "
                        f"update interval [{ev.first_update_id}, {ev.final_update_id}] with "
                        f"[{prev_first_id}, {prev_final_id}]."
                    )
            last_delta_by_pair[pair_key] = (ev.first_update_id, ev.final_update_id, eff_ts)
    elif fidelity_tier == "trade_replay":
        last_seq_by_pair: dict[tuple[str, str], tuple[int, datetime]] = {}
        for ev, _ in ordered:
            if ev.sequence_id is None:
                continue
            pair_key = (ev.exchange, ev.symbol)
            eff_ts = event_effective_timestamp(ev, availability_mode)
            prev_info = last_seq_by_pair.get(pair_key)
            if prev_info is not None:
                prev_seq, prev_ts = prev_info
                if ev.sequence_id > prev_seq + 1:
                    sequence_gaps.append(
                        SequenceGapRecord(
                            exchange=ev.exchange,
                            symbol=ev.symbol,
                            expected_sequence_id=prev_seq + 1,
                            actual_sequence_id=ev.sequence_id,
                            previous_timestamp_utc=prev_ts,
                            current_timestamp_utc=eff_ts,
                        )
                    )
            last_seq_by_pair[pair_key] = (ev.sequence_id, eff_ts)

    overlapping_sessions = _detect_overlapping_sessions(session_bounds)
    if overlapping_sessions:
        notes.append(
            f"Detected {len(overlapping_sessions)} overlapping collector session pair(s)."
        )
    if sequence_gaps:
        notes.append(
            f"Detected {len(sequence_gaps)} sequence gap(s); no synthetic events were interpolated."
        )

    report = DataQualityReport(
        dataset_id=dataset_id,
        validation_mode=validation_mode,
        availability_mode=availability_mode,
        fidelity_tier=fidelity_tier,
        total_input_records=total_input,
        accepted_records=len(ordered),
        rejected_records=rejected,
        duplicate_count=duplicates,
        conflict_count=conflicts_count,
        quarantined_count=quarantined,
        out_of_order_count=out_of_order,
        stale_book_check_status="unavailable",
        stale_book_count=None,
        crossed_book_count=crossed_books,
        missing_timestamp_count=missing_ts,
        malformed_record_count=malformed,
        conflicts=tuple(conflicts),
        sequence_gaps=tuple(sequence_gaps),
        clock_skews=tuple(clock_skews),
        overlapping_sessions=overlapping_sessions,
        notes=tuple(notes),
    )
    return ordered, report
