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


__all__ = [
    "HistoricalDatasetSource",
    "ScheduledEnvelope",
    "resolve_effective_timestamp",
]
