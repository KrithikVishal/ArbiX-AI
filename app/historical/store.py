"""Partitioned gzip JSONL historical store with SHA-256 integrity & SQLite index (Milestone 10.1).

Storage layout:
    <dataset_dir>/
        manifest.json
        data_quality_report.json
        index.sqlite          (metadata & partition ranges ONLY; no bulk event blobs)
        <exchange>/<BASE_QUOTE>/<YYYY-MM-DD>.jsonl.gz

Filesystem isolation guarantees:
- Strict ``dataset_id`` validation (no separators, traversal, or invalid chars).
- Strict relative partition path validation (no ``..``, absolute paths, or backslashes).
- Path-relative containment checks via ``Path.relative_to()`` (never string prefix).
- Rejects symlinks on dataset directory, partition directories, and partition/metadata files.
- Revalidates paths immediately before opening every file.
- Exclusive directory creation (``mode=0o700, exist_ok=False``).
- Temp files created strictly inside the destination directory.

Gzip sequential-read limitation:
    Ordinary gzip partitions support sequential streaming only. Random seeking via
    a decompressed line index is NOT supported. Deterministic resume requires
    replay-from-partition-start or future chunked/block-indexed compression.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterator, Sequence

from app.historical.exceptions import (
    DatasetIntegrityError,
    DatasetLimitExceededError,
    DatasetNotFoundError,
)
from app.historical.fs_security import create_private_dir, is_reparse_or_symlink
from app.historical.models import (
    DEFAULT_MAX_ACTIVE_SYMBOLS,
    DEFAULT_MAX_EVENT_BYTES,
    FIDELITY_LIMITATIONS,
    GZIP_RESUME_STRATEGY_NOTE,
    AvailabilityMode,
    DataQualityReport,
    DatasetManifest,
    FidelityTier,
    HistoricalEvent,
    PartitionManifestEntry,
    SkewPolicy,
    ValidationMode,
    validate_dataset_id,
    validate_partition_relative_path,
)
from app.historical.validation import (
    event_effective_timestamp,
    parse_strict_historical_json,
    validate_event_dict,
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using fixed-size streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _reject_symlink_components(base_dir: Path, relative_parts: tuple[str, ...]) -> Path:
    """Walk ``relative_parts`` under ``base_dir``, rejecting any symlink or reparse point."""
    if is_reparse_or_symlink(base_dir):
        raise DatasetIntegrityError(
            f"SYMLINK_REJECTED: directory '{base_dir}' cannot be a symlink or reparse point."
        )
    current = base_dir
    for part in relative_parts:
        current = current / part
        if is_reparse_or_symlink(current):
            raise DatasetIntegrityError(
                f"SYMLINK_REJECTED: path component '{current}' cannot be a symlink or reparse point."
            )
    resolved_base = base_dir.resolve()
    resolved_target = current.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise DatasetIntegrityError(
            f"PATH_TRAVERSAL_REJECTED: '{current}' escapes base directory '{resolved_base}'."
        ) from exc
    return resolved_target


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _write_metadata_index(dataset_dir: Path, manifest: DatasetManifest) -> None:
    """Create a lightweight SQLite metadata/partition index (no bulk event blobs)."""
    index_path = dataset_dir / "index.sqlite"
    conn = sqlite3.connect(str(index_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dataset_metadata (
                dataset_id TEXT PRIMARY KEY,
                schema_version TEXT NOT NULL,
                fidelity_tier TEXT NOT NULL,
                availability_mode TEXT NOT NULL,
                validation_mode TEXT NOT NULL,
                skew_policy TEXT NOT NULL,
                start_timestamp_utc TEXT NOT NULL,
                end_timestamp_utc TEXT NOT NULL,
                total_records INTEGER NOT NULL,
                manifest_sha256 TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS partitions (
                relative_path TEXT PRIMARY KEY,
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                partition_date TEXT NOT NULL,
                record_count INTEGER NOT NULL,
                first_timestamp_utc TEXT NOT NULL,
                last_timestamp_utc TEXT NOT NULL,
                compressed_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO dataset_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                manifest.dataset_id,
                manifest.schema_version,
                manifest.fidelity_tier,
                manifest.availability_mode,
                manifest.validation_mode,
                manifest.skew_policy,
                manifest.start_timestamp_utc.isoformat(),
                manifest.end_timestamp_utc.isoformat(),
                manifest.total_records,
                manifest.manifest_sha256,
            ),
        )
        for p in manifest.partitions:
            conn.execute(
                "INSERT INTO partitions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    p.relative_path,
                    p.exchange,
                    p.symbol,
                    p.partition_date,
                    p.record_count,
                    p.first_timestamp_utc.isoformat(),
                    p.last_timestamp_utc.isoformat(),
                    p.compressed_bytes,
                    p.sha256,
                ),
            )
        conn.commit()
    finally:
        conn.close()


import re as _re

_EXCHANGE_COMPONENT_RE = _re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_UNSAFE_COMPONENT_CHAR_RE = _re.compile(r"[^A-Za-z0-9.-]")


def _validate_exchange_component(exchange: str) -> str:
    """Validate exchange identifier as a safe single path component."""
    if not isinstance(exchange, str) or not _EXCHANGE_COMPONENT_RE.match(exchange):
        raise DatasetIntegrityError(
            f"INVALID_EXCHANGE_ID: exchange {exchange!r} is not a safe path component."
        )
    if ".." in exchange:
        raise DatasetIntegrityError(
            f"INVALID_EXCHANGE_ID: exchange {exchange!r} cannot contain '..'."
        )
    return exchange


def _safe_symbol_dirname(symbol: str) -> str:
    """Injectively encode a trading symbol into a deterministic safe path component.

    Characters in ``[A-Za-z0-9.-]`` pass through verbatim; every other character
    (including ``/``, ``\\``, and ``_`` itself) is encoded as ``_<hex>_``.
    Thus ``A/B_C`` -> ``A_2f_B_5f_C`` and ``A_B/C`` -> ``A_5f_B_2f_C`` (collision-free).
    """
    encoded = _UNSAFE_COMPONENT_CHAR_RE.sub(lambda m: f"_{ord(m.group(0)):x}_", symbol)
    if not encoded or ".." in encoded:
        raise DatasetIntegrityError(
            f"INVALID_SYMBOL_COMPONENT: symbol {symbol!r} cannot produce a safe path component."
        )
    return encoded


class HistoricalDatasetStore:
    """Writes, verifies, and streams partitioned gzip JSONL historical datasets."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)

    def _safe_dataset_dir(self, dataset_id: str) -> Path:
        try:
            clean_id = validate_dataset_id(dataset_id)
        except ValueError as exc:
            raise DatasetIntegrityError(f"INVALID_DATASET_ID: {exc}") from exc
        if is_reparse_or_symlink(self.root_dir):
            raise DatasetIntegrityError(
                f"SYMLINK_REJECTED: root directory '{self.root_dir}' cannot be a symlink or reparse point."
            )
        candidate = self.root_dir / clean_id
        if is_reparse_or_symlink(candidate):
            raise DatasetIntegrityError(
                f"SYMLINK_REJECTED: dataset directory '{candidate}' cannot be a symlink or reparse point."
            )
        resolved_root = self.root_dir.resolve(strict=False)
        resolved_candidate = candidate.resolve(strict=False)
        try:
            resolved_candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise DatasetIntegrityError(
                f"PATH_TRAVERSAL_REJECTED: dataset path '{candidate}' escapes root '{resolved_root}'."
            ) from exc
        return candidate

    def dataset_path(self, dataset_id: str) -> Path:
        return self._safe_dataset_dir(dataset_id)

    def _safe_partition_path(self, base_dir: Path, relative_path: str) -> Path:
        try:
            clean_rel = validate_partition_relative_path(relative_path)
        except ValueError as exc:
            raise DatasetIntegrityError(f"PARTITION_PATH_TRAVERSAL: {exc}") from exc
        parts = tuple(clean_rel.split("/"))
        return _reject_symlink_components(base_dir, parts)

    def write_dataset(
        self,
        *,
        dataset_id: str,
        ordered_events: Sequence[tuple[HistoricalEvent, str]],
        quality_report: DataQualityReport,
        fidelity_tier: FidelityTier,
        availability_mode: AvailabilityMode,
        validation_mode: ValidationMode,
        skew_policy: SkewPolicy,
    ) -> DatasetManifest:
        """Write deterministic gzip JSONL partitions, manifest, report, and index."""
        if not ordered_events:
            raise DatasetIntegrityError(
                "EMPTY_DATASET: cannot write a historical dataset with zero accepted events."
            )

        grouped: dict[tuple[str, str, str], list[HistoricalEvent]] = defaultdict(list)
        exchanges_set: set[str] = set()
        symbols_set: set[str] = set()
        sessions_set: set[str] = set()
        all_ts: list[datetime] = []

        for ev, _ in ordered_events:
            _validate_exchange_component(ev.exchange)
            eff_ts = event_effective_timestamp(ev, availability_mode)
            part_date = eff_ts.strftime("%Y-%m-%d")
            grouped[(ev.exchange, ev.symbol, part_date)].append(ev)
            exchanges_set.add(ev.exchange)
            symbols_set.add(ev.symbol)
            if ev.collector_session_id is not None:
                sessions_set.add(ev.collector_session_id)
            all_ts.append(eff_ts)

        # Pre-compute and verify collision-free partition paths BEFORE creating directories or writing.
        planned_paths: dict[tuple[str, str, str], str] = {}
        seen_rel_paths: dict[str, tuple[str, str, str]] = {}
        for key in sorted(grouped.keys()):
            exchange, symbol, part_date = key
            rel_path = f"{exchange}/{_safe_symbol_dirname(symbol)}/{part_date}.jsonl.gz"
            if rel_path in seen_rel_paths:
                other = seen_rel_paths[rel_path]
                raise DatasetIntegrityError(
                    f"PARTITION_PATH_COLLISION: distinct partition keys {other} and {key} "
                    f"both map to '{rel_path}'."
                )
            seen_rel_paths[rel_path] = key
            planned_paths[key] = rel_path

        target_dir = self._safe_dataset_dir(dataset_id)
        if target_dir.exists():
            raise DatasetIntegrityError(
                f"DATASET_EXISTS: destination '{target_dir}' already exists."
            )
        self.root_dir.mkdir(parents=True, exist_ok=True)
        try:
            create_private_dir(target_dir)
        except FileExistsError as exc:
            raise DatasetIntegrityError(
                f"DATASET_EXISTS: destination '{target_dir}' already exists."
            ) from exc

        partition_entries: list[PartitionManifestEntry] = []
        for key in sorted(grouped.keys()):
            exchange, symbol, part_date = key
            events_in_part = grouped[key]
            rel_path = planned_paths[key]
            part_file = self._safe_partition_path(target_dir, rel_path)
            if part_file.exists():
                raise DatasetIntegrityError(
                    f"PARTITION_EXISTS: refusing to overwrite existing partition '{part_file}'."
                )
            part_file.parent.mkdir(parents=True, exist_ok=True)

            lines: list[bytes] = []
            part_ts: list[datetime] = []
            for ev in events_in_part:
                part_ts.append(event_effective_timestamp(ev, availability_mode))
                encoded = (
                    json.dumps(
                        ev.model_dump(mode="json"),
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                ).encode("utf-8")
                lines.append(encoded)

            fd, tmp_name = tempfile.mkstemp(
                dir=str(part_file.parent), prefix=".tmp_", suffix=".jsonl.gz"
            )
            try:
                with os.fdopen(fd, "wb") as raw_fh:
                    # mtime=0 ensures deterministic gzip header across identical re-imports.
                    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
                        for line in lines:
                            gz.write(line)
                    raw_fh.flush()
                    os.fsync(raw_fh.fileno())
                os.replace(tmp_name, part_file)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise

            partition_entries.append(
                PartitionManifestEntry(
                    relative_path=rel_path,
                    exchange=exchange,
                    symbol=symbol,
                    partition_date=part_date,
                    record_count=len(events_in_part),
                    first_timestamp_utc=min(part_ts),
                    last_timestamp_utc=max(part_ts),
                    compressed_bytes=part_file.stat().st_size,
                    sha256=sha256_file(part_file),
                )
            )

        manifest_base = DatasetManifest(
            dataset_id=dataset_id,
            fidelity_tier=fidelity_tier,
            availability_mode=availability_mode,
            validation_mode=validation_mode,
            skew_policy=skew_policy,
            exchanges=tuple(sorted(exchanges_set)),
            symbols=tuple(sorted(symbols_set)),
            collector_sessions=tuple(sorted(sessions_set)),
            start_timestamp_utc=min(all_ts),
            end_timestamp_utc=max(all_ts),
            total_records=len(ordered_events),
            partitions=tuple(partition_entries),
            gzip_resume_strategy=GZIP_RESUME_STRATEGY_NOTE,
            limitations=FIDELITY_LIMITATIONS[fidelity_tier],
        )
        manifest = manifest_base.model_copy(
            update={"manifest_sha256": manifest_base.compute_canonical_sha256()}
        )

        manifest_bytes = (
            json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        ).encode("utf-8")
        report_bytes = (
            json.dumps(
                quality_report.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False
            )
            + "\n"
        ).encode("utf-8")

        _atomic_write_bytes(target_dir / "manifest.json", manifest_bytes)
        _atomic_write_bytes(target_dir / "data_quality_report.json", report_bytes)
        _write_metadata_index(target_dir, manifest)
        return manifest

    def load_manifest(self, dataset_id: str) -> DatasetManifest:
        """Load and validate a dataset manifest from disk (verifies manifest SHA-256)."""
        base_dir = self._safe_dataset_dir(dataset_id)
        if not base_dir.exists() or not base_dir.is_dir():
            raise DatasetNotFoundError(
                f"DATASET_NOT_FOUND: dataset directory not found at '{base_dir}'."
            )
        manifest_path = _reject_symlink_components(base_dir, ("manifest.json",))
        if not manifest_path.exists() or not manifest_path.is_file():
            raise DatasetNotFoundError(
                f"DATASET_NOT_FOUND: manifest not found at '{manifest_path}'."
            )
        parsed = parse_strict_historical_json(manifest_path.read_text(encoding="utf-8"))
        try:
            manifest = DatasetManifest.model_validate(parsed)
        except Exception as exc:
            raise DatasetIntegrityError(f"MANIFEST_SCHEMA_INVALID: {exc}") from exc
        expected_sha = manifest.compute_canonical_sha256()
        if manifest.manifest_sha256 != expected_sha:
            raise DatasetIntegrityError(
                f"MANIFEST_CHECKSUM_MISMATCH: expected '{expected_sha}', "
                f"got '{manifest.manifest_sha256}'."
            )
        return manifest

    def verify_integrity(self, dataset_id: str) -> DatasetManifest:
        """Verify manifest hash, every partition's safe containment, size, and SHA-256."""
        manifest = self.load_manifest(dataset_id)
        base_dir = self._safe_dataset_dir(dataset_id)

        for part in manifest.partitions:
            part_path = self._safe_partition_path(base_dir, part.relative_path)
            if not part_path.exists() or not part_path.is_file():
                raise DatasetIntegrityError(
                    f"PARTITION_MISSING: partition file missing at '{part_path}'."
                )
            actual_size = part_path.stat().st_size
            if actual_size != part.compressed_bytes:
                raise DatasetIntegrityError(
                    f"PARTITION_SIZE_MISMATCH: '{part.relative_path}' expected "
                    f"{part.compressed_bytes} bytes, got {actual_size}."
                )
            actual_sha = sha256_file(part_path)
            if actual_sha != part.sha256:
                raise DatasetIntegrityError(
                    f"PARTITION_CHECKSUM_MISMATCH: '{part.relative_path}' expected "
                    f"sha256 '{part.sha256}', got '{actual_sha}'."
                )
        return manifest

    def stream_events(
        self,
        dataset_id: str,
        *,
        exchange: str | None = None,
        symbol: str | None = None,
        max_event_bytes: int = DEFAULT_MAX_EVENT_BYTES,
        max_active_symbols: int = DEFAULT_MAX_ACTIVE_SYMBOLS,
        verify_first: bool = True,
    ) -> Iterator[HistoricalEvent]:
        """Stream validated events sequentially from verified gzip JSONL partitions.

        Never loads the full dataset into memory. Revalidates each partition path
        (including symlink and relative-containment checks) immediately before opening.
        """
        manifest = (
            self.verify_integrity(dataset_id) if verify_first else self.load_manifest(dataset_id)
        )
        base_dir = self._safe_dataset_dir(dataset_id)
        norm_ex = exchange.lower() if exchange is not None else None
        norm_sym = symbol.upper() if symbol is not None else None
        seen_symbols: set[tuple[str, str]] = set()

        for part in manifest.partitions:
            if norm_ex is not None and part.exchange != norm_ex:
                continue
            if norm_sym is not None and part.symbol != norm_sym:
                continue

            pair = (part.exchange, part.symbol)
            if pair not in seen_symbols:
                if len(seen_symbols) >= max_active_symbols:
                    raise DatasetLimitExceededError(
                        f"MAX_ACTIVE_SYMBOLS_EXCEEDED: limit {max_active_symbols} exceeded."
                    )
                seen_symbols.add(pair)

            # Revalidate immediately before opening.
            part_path = self._safe_partition_path(base_dir, part.relative_path)
            try:
                with gzip.open(part_path, "rb") as gz:
                    while True:
                        raw_line = gz.readline(max_event_bytes + 1)
                        if not raw_line:
                            break
                        if len(raw_line) > max_event_bytes:
                            raise DatasetLimitExceededError(
                                f"EVENT_TOO_LARGE: event in '{part.relative_path}' exceeds "
                                f"{max_event_bytes} bytes."
                            )
                        text = raw_line.decode("utf-8").strip()
                        if not text:
                            continue
                        parsed = parse_strict_historical_json(text)
                        if not isinstance(parsed, dict):
                            raise DatasetIntegrityError(
                                f"MALFORMED_RECORD: expected object in '{part.relative_path}'."
                            )
                        yield validate_event_dict(parsed, expected_tier=manifest.fidelity_tier)
            except (OSError, EOFError, UnicodeDecodeError) as exc:
                raise DatasetIntegrityError(
                    f"CORRUPTED_PARTITION: failed streaming '{part.relative_path}' ({exc})."
                ) from exc
