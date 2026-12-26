"""Strict, bounded, read-only loader for optional external scan JSON files (Milestone 9.2).

Validation guarantees:
- Hard file-size cap (default 10 MiB) enforced via bounded read before JSON decoding.
- Rejects duplicate JSON keys at every nesting level.
- Rejects ``NaN``, ``Infinity``, and ``-Infinity`` constants.
- Decodes JSON floats as exact ``Decimal`` (never binary float).
- Strict Pydantic v2 schema validation (``extra="forbid"``, UTC timestamps,
  bounded strings, bounded record count).
- Rejects protected database/WAL/SHM/journal paths and hard links to them.
- Zero partial ingestion: any invalid input raises ``AnalystDataError``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.analyst.exceptions import AnalystDataError
from app.analyst.models import ScanFileEnvelope

DEFAULT_MAX_SCAN_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB
DEFAULT_MAX_SCAN_RECORDS = 50_000


def _reject_non_finite_constant(token: str) -> Any:
    raise AnalystDataError(
        f"SCAN_FILE_NON_FINITE_NUMBER: JSON constant '{token}' is not permitted."
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AnalystDataError(
                f"SCAN_FILE_DUPLICATE_KEY: duplicate JSON key '{key}' is not permitted."
            )
        result[key] = value
    return result


def parse_strict_json_decimal(raw_text: str, *, error_prefix: str = "SCAN_FILE") -> Any:
    """Parse JSON strictly rejecting duplicate keys, NaN, and Infinity."""
    try:
        return json.loads(
            raw_text,
            parse_float=Decimal,
            parse_constant=_reject_non_finite_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except AnalystDataError:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise AnalystDataError(
            f"{error_prefix}_INVALID_JSON: malformed JSON payload ({exc})."
        ) from exc


def _check_not_protected_path(candidate: Path, protected_paths: Iterable[Path]) -> None:
    resolved_candidate = candidate.resolve(strict=False)
    for protected in protected_paths:
        resolved_protected = protected.resolve(strict=False)
        if resolved_candidate == resolved_protected:
            raise AnalystDataError(
                f"SCAN_FILE_PROTECTED_PATH: scan file '{candidate}' cannot reference "
                f"protected database file '{protected}'."
            )
        if candidate.exists() and protected.exists():
            try:
                if os.path.samefile(candidate, protected):
                    raise AnalystDataError(
                        f"SCAN_FILE_PROTECTED_PATH: scan file '{candidate}' refers to the "
                        f"same underlying file as protected path '{protected}'."
                    )
            except OSError:
                pass


def load_scan_file(
    scan_path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_SCAN_FILE_BYTES,
    max_records: int = DEFAULT_MAX_SCAN_RECORDS,
    protected_paths: Iterable[Path] = (),
) -> tuple[Path, ScanFileEnvelope]:
    """Validate and load an external rejected-opportunity scan JSON file strictly."""
    if max_bytes <= 0:
        raise AnalystDataError("SCAN_FILE_CONFIG_INVALID: max_bytes must be positive.")
    if max_records <= 0:
        raise AnalystDataError("SCAN_FILE_CONFIG_INVALID: max_records must be positive.")

    path = Path(scan_path).expanduser()
    _check_not_protected_path(path, protected_paths)

    if not path.exists() or not path.is_file():
        raise AnalystDataError(
            f"SCAN_FILE_NOT_FOUND: scan JSON file does not exist or is not a regular file: '{path}'."
        )

    resolved = path.resolve()
    with resolved.open("rb") as fh:
        raw_bytes = fh.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise AnalystDataError(
            f"SCAN_FILE_TOO_LARGE: scan file '{resolved}' exceeds {max_bytes} byte limit."
        )

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AnalystDataError(
            f"SCAN_FILE_INVALID_ENCODING: scan file '{resolved}' is not valid UTF-8."
        ) from exc

    parsed = parse_strict_json_decimal(raw_text, error_prefix="SCAN_FILE")
    if not isinstance(parsed, dict):
        raise AnalystDataError(
            "SCAN_FILE_SCHEMA_INVALID: top-level scan JSON payload must be an object."
        )

    raw_records = parsed.get("rejected_opportunities")
    if isinstance(raw_records, list) and len(raw_records) > max_records:
        raise AnalystDataError(
            f"SCAN_FILE_TOO_MANY_RECORDS: found {len(raw_records)} records, "
            f"exceeding maximum {max_records}."
        )

    try:
        envelope = ScanFileEnvelope.model_validate(parsed)
    except ValidationError as exc:
        raise AnalystDataError(
            f"SCAN_FILE_SCHEMA_INVALID: scan JSON failed strict schema validation ({exc.error_count()} error(s))."
        ) from exc

    if len(envelope.rejected_opportunities) > max_records:
        raise AnalystDataError(
            f"SCAN_FILE_TOO_MANY_RECORDS: {len(envelope.rejected_opportunities)} exceeds maximum {max_records}."
        )
    return resolved, envelope
