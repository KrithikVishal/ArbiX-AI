"""Offline historical dataset importer (Milestone 10.1 primary deliverable).

Format & memory semantics:
- ``.jsonl`` is the preferred input format (read line-by-line with ``max_event_bytes``).
- ``.json`` array input is supported ONLY with a hard ``max_json_file_bytes`` cap
  (default 10 MiB) enforced before parsing; it is NOT streaming.
- Ordering and deduplication retain up to ``max_reorder_buffer_events`` events in
  memory (bounded in-memory import, NOT unbounded external merge-sort). Datasets
  exceeding ``max_reorder_buffer_events`` fail explicitly with
  ``DatasetLimitExceededError``.
- The resulting partitioned ``.jsonl.gz`` dataset supports true streaming reads via
  ``HistoricalDatasetStore.stream_events()``.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator, Sequence

from app.historical.exceptions import DatasetIntegrityError, DatasetLimitExceededError
from app.historical.models import (
    DEFAULT_MAX_ACTIVE_SYMBOLS,
    DEFAULT_MAX_EVENT_BYTES,
    DEFAULT_MAX_EXCHANGE_SKEW_SECONDS,
    DEFAULT_MAX_JSON_FILE_BYTES,
    DEFAULT_MAX_REORDER_BUFFER_EVENTS,
    AvailabilityMode,
    DataQualityReport,
    DatasetManifest,
    FidelityTier,
    SkewPolicy,
    ValidationMode,
    validate_dataset_id,
)
from app.historical.store import HistoricalDatasetStore
from app.historical.validation import parse_strict_historical_json, validate_and_order_events


def _iter_raw_records(
    input_paths: Sequence[Path],
    *,
    max_event_bytes: int,
    max_json_file_bytes: int,
) -> Iterator[dict[str, Any]]:
    for path in input_paths:
        if not path.exists() or not path.is_file():
            raise DatasetIntegrityError(
                f"INPUT_FILE_NOT_FOUND: input dataset file does not exist: '{path}'."
            )
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("rb") as fh:
                while True:
                    raw_line = fh.readline(max_event_bytes + 1)
                    if not raw_line:
                        break
                    if len(raw_line) > max_event_bytes:
                        raise DatasetLimitExceededError(
                            f"EVENT_TOO_LARGE: line in '{path}' exceeds {max_event_bytes} bytes."
                        )
                    text = raw_line.decode("utf-8").strip()
                    if not text:
                        continue
                    parsed = parse_strict_historical_json(text)
                    yield parsed  # type: ignore[misc]
        elif suffix == ".json":
            with path.open("rb") as fh:
                raw_bytes = fh.read(max_json_file_bytes + 1)
            if len(raw_bytes) > max_json_file_bytes:
                raise DatasetLimitExceededError(
                    f"JSON_FILE_TOO_LARGE: non-streaming JSON file '{path}' exceeds "
                    f"{max_json_file_bytes} byte limit. Convert to .jsonl instead."
                )
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DatasetIntegrityError(
                    f"INVALID_ENCODING: '{path}' is not valid UTF-8."
                ) from exc
            parsed = parse_strict_historical_json(raw_text)
            if not isinstance(parsed, list):
                raise DatasetIntegrityError(
                    f"INVALID_INPUT_FORMAT: JSON file '{path}' must contain a top-level array of events."
                )
            for item in parsed:
                yield item
        else:
            raise DatasetIntegrityError(
                f"UNSUPPORTED_INPUT_EXTENSION: '{path.suffix}' not supported (use .jsonl or .json)."
            )


def import_dataset(
    input_paths: Sequence[str | Path],
    *,
    output_root: str | Path,
    dataset_id: str,
    fidelity_tier: FidelityTier,
    availability_mode: AvailabilityMode = "arrival_time",
    validation_mode: ValidationMode = "strict",
    skew_policy: SkewPolicy = "reject",
    max_skew_seconds: Decimal = DEFAULT_MAX_EXCHANGE_SKEW_SECONDS,
    max_event_bytes: int = DEFAULT_MAX_EVENT_BYTES,
    max_json_file_bytes: int = DEFAULT_MAX_JSON_FILE_BYTES,
    max_reorder_buffer_events: int = DEFAULT_MAX_REORDER_BUFFER_EVENTS,
    max_active_symbols: int = DEFAULT_MAX_ACTIVE_SYMBOLS,
) -> tuple[DatasetManifest, DataQualityReport]:
    """Import and strictly validate local historical dataset files into partitioned storage."""
    if not input_paths:
        raise DatasetIntegrityError("NO_INPUT_FILES: at least one input file is required.")
    try:
        validate_dataset_id(dataset_id)
    except ValueError as exc:
        raise DatasetIntegrityError(f"INVALID_DATASET_ID: {exc}") from exc
    if (
        max_event_bytes <= 0
        or max_json_file_bytes <= 0
        or max_reorder_buffer_events <= 0
        or max_active_symbols <= 0
    ):
        raise DatasetIntegrityError("INVALID_LIMITS: size and buffer limits must be positive.")

    paths = [Path(p).expanduser().resolve() for p in input_paths]
    raw_iter = _iter_raw_records(
        paths,
        max_event_bytes=max_event_bytes,
        max_json_file_bytes=max_json_file_bytes,
    )

    ordered, quality_report = validate_and_order_events(
        raw_iter,
        dataset_id=dataset_id,
        fidelity_tier=fidelity_tier,
        availability_mode=availability_mode,
        validation_mode=validation_mode,
        skew_policy=skew_policy,
        max_skew_seconds=max_skew_seconds,
        max_reorder_buffer_events=max_reorder_buffer_events,
        max_active_symbols=max_active_symbols,
    )

    store = HistoricalDatasetStore(output_root)
    manifest = store.write_dataset(
        dataset_id=dataset_id,
        ordered_events=ordered,
        quality_report=quality_report,
        fidelity_tier=fidelity_tier,
        availability_mode=availability_mode,
        validation_mode=validation_mode,
        skew_policy=skew_policy,
    )
    return manifest, quality_report
