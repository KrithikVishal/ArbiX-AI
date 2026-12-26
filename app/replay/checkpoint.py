"""Versioned atomic sibling JSON checkpoint and recovery verification (Milestone 10.2c).

Preserves architecture §8:
- DB-first, checkpoint-second persistence order.
- Atomic same-directory temp file -> flush -> fsync -> os.replace.
- Explicit crash-recovery divergence detection:
  - ``DB_AHEAD_OF_CHECKPOINT_OPERATOR_REQUIRED``
  - ``CHECKPOINT_AHEAD_OF_DB_OPERATOR_REQUIRED``
  - ``PERSISTENCE_ANCHOR_MISMATCH``
  - ``CHECKPOINT_CHECKSUM_MISMATCH``
- Logical cursor (``partition_relative_path``, ``logical_line_index``, ``last_event_hash``)
  only — never claims constant-time gzip byte seeking.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform as _platform
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.historical.fs_security import is_reparse_or_symlink
from app.historical.models import AvailabilityMode, FidelityTier
from app.historical.validation import parse_strict_historical_json
from app.replay.config import (
    DEFAULT_MAX_CHECKPOINT_BYTES,
    REPLAY_ENGINE_VERSION,
    ReplaySpec,
)
from app.replay.exceptions import (
    CheckpointCompatibilityError,
    CheckpointIntegrityError,
    ReplayLimitExceededError,
)

CHECKPOINT_SCHEMA_VERSION = "1.0.0"


def _compute_checkpoint_sha256(body: dict[str, Any]) -> str:
    data = dict(body)
    data.pop("checkpoint_sha256", None)
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class ReplayCheckpoint(BaseModel):
    """Versioned immutable checkpoint record storing logical cursor and DB anchor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Compatibility header
    schema_version: str = CHECKPOINT_SCHEMA_VERSION
    engine_version: str = REPLAY_ENGINE_VERSION
    python_version: str = Field(default_factory=lambda: sys.version.split()[0])
    sqlite_version: str = Field(default_factory=lambda: sqlite3.sqlite_version)
    replay_spec_id: str
    dataset_manifest_sha256: str
    availability_mode: AvailabilityMode
    fidelity_tier: FidelityTier

    # Logical cursor (sequential gzip resume, NOT a byte offset)
    partition_relative_path: str
    logical_line_index: int = Field(..., ge=0)
    emitted_event_count: int = Field(..., ge=0)
    last_event_hash: str

    # Clock & diagnostics
    clock_now_utc: datetime
    ambiguity_count: int = Field(default=0, ge=0)
    late_dropped_events: int = Field(default=0, ge=0)

    # Reconstructed book state & consumed liquidity
    market_state_snapshot: dict[str, Any] = Field(default_factory=dict)
    consumed_liquidity: dict[str, str] = Field(default_factory=dict)

    # Deterministic ordinals
    next_execution_ordinal: int = Field(..., ge=1)

    # Persistence anchor verified against recovered replay.db
    replay_db_entry_seq: int = Field(..., ge=0)
    last_persisted_execution_id: str | None = None
    persisted_execution_count: int = Field(..., ge=0)
    portfolio_state_digest: str

    # Self-integrity SHA-256 over canonical JSON excluding checkpoint_sha256
    checkpoint_sha256: str = ""

    def sealed(self) -> "ReplayCheckpoint":
        """Return a copy populated with its canonical ``checkpoint_sha256``."""
        digest = _compute_checkpoint_sha256(self.model_dump(mode="json"))
        return self.model_copy(update={"checkpoint_sha256": digest})


class CheckpointManager:
    """Writes and verifies atomic sibling JSON checkpoints inside ``checkpoints_dir``."""

    def __init__(
        self,
        checkpoints_dir: str | Path,
        *,
        max_checkpoint_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES,
    ) -> None:
        self._dir = Path(checkpoints_dir)
        self._max_checkpoint_bytes = max_checkpoint_bytes

    def save_atomic(self, checkpoint: ReplayCheckpoint, *, sequence: int) -> Path:
        """Seal and atomically write ``ckpt_<sequence:08d>.json``."""
        sealed = checkpoint.sealed()
        encoded = (
            json.dumps(sealed.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        ).encode("utf-8")
        if len(encoded) > self._max_checkpoint_bytes:
            raise ReplayLimitExceededError(
                f"CHECKPOINT_TOO_LARGE: {len(encoded)} bytes exceeds "
                f"{self._max_checkpoint_bytes} bytes."
            )

        self._dir.mkdir(parents=True, exist_ok=True)
        target = self._dir / f"ckpt_{sequence:08d}.json"
        fd, tmp_name = tempfile.mkstemp(dir=str(self._dir), prefix=".tmp_ckpt_", suffix=".json")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target

    def load_and_verify(
        self,
        path: str | Path,
        *,
        expected_spec: ReplaySpec,
        recovered_entry_seq: int,
        recovered_last_execution_id: str | None,
        recovered_execution_count: int,
        recovered_portfolio_state_digest: str,
    ) -> ReplayCheckpoint:
        """Load, verify checksum, check compatibility, and verify DB persistence anchor."""
        ckpt_path = Path(path)
        if not ckpt_path.exists() or not ckpt_path.is_file():
            raise CheckpointIntegrityError(f"CHECKPOINT_MISSING: '{ckpt_path}' not found.")
        try:
            flagged = is_reparse_or_symlink(ckpt_path)
        except OSError as exc:
            raise CheckpointIntegrityError(
                f"CHECKPOINT_STAT_FAILED: cannot safely stat checkpoint '{ckpt_path}' ({exc})."
            ) from exc
        if flagged:
            raise CheckpointIntegrityError(
                f"SYMLINK_REJECTED: checkpoint '{ckpt_path}' is a symlink or reparse point."
            )
        size = ckpt_path.stat().st_size
        if size > self._max_checkpoint_bytes:
            raise ReplayLimitExceededError(
                f"CHECKPOINT_TOO_LARGE: {size} bytes exceeds {self._max_checkpoint_bytes} bytes."
            )

        try:
            parsed = parse_strict_historical_json(ckpt_path.read_text(encoding="utf-8"))
            ckpt = ReplayCheckpoint.model_validate(parsed)
        except Exception as exc:
            raise CheckpointIntegrityError(
                f"CHECKPOINT_SCHEMA_INVALID: '{ckpt_path}' ({exc})."
            ) from exc

        expected_sha = _compute_checkpoint_sha256(ckpt.model_dump(mode="json"))
        if ckpt.checkpoint_sha256 != expected_sha:
            raise CheckpointIntegrityError(
                f"CHECKPOINT_CHECKSUM_MISMATCH: expected '{expected_sha}', "
                f"got '{ckpt.checkpoint_sha256}'."
            )

        # Compatibility checks
        if ckpt.schema_version != CHECKPOINT_SCHEMA_VERSION:
            raise CheckpointCompatibilityError(
                f"CHECKPOINT_SCHEMA_MISMATCH: expected '{CHECKPOINT_SCHEMA_VERSION}', "
                f"got '{ckpt.schema_version}'."
            )
        if ckpt.replay_spec_id != expected_spec.replay_spec_id:
            raise CheckpointCompatibilityError(
                f"CHECKPOINT_SPEC_MISMATCH: expected '{expected_spec.replay_spec_id}', "
                f"got '{ckpt.replay_spec_id}'."
            )
        if ckpt.dataset_manifest_sha256 != expected_spec.dataset_manifest_sha256:
            raise CheckpointCompatibilityError(
                "CHECKPOINT_DATASET_MISMATCH: dataset_manifest_sha256 does not match."
            )

        # Crash-recovery DB divergence matrix (architecture §8.3)
        if (
            recovered_entry_seq > ckpt.replay_db_entry_seq
            or recovered_execution_count > ckpt.persisted_execution_count
        ):
            raise CheckpointIntegrityError(
                f"DB_AHEAD_OF_CHECKPOINT_OPERATOR_REQUIRED: DB entry_seq={recovered_entry_seq} "
                f"(execs={recovered_execution_count}) > checkpoint entry_seq="
                f"{ckpt.replay_db_entry_seq} (execs={ckpt.persisted_execution_count})."
            )
        if (
            recovered_entry_seq < ckpt.replay_db_entry_seq
            or recovered_execution_count < ckpt.persisted_execution_count
        ):
            raise CheckpointIntegrityError(
                f"CHECKPOINT_AHEAD_OF_DB_OPERATOR_REQUIRED: DB entry_seq={recovered_entry_seq} "
                f"(execs={recovered_execution_count}) < checkpoint entry_seq="
                f"{ckpt.replay_db_entry_seq} (execs={ckpt.persisted_execution_count})."
            )
        if (
            recovered_last_execution_id != ckpt.last_persisted_execution_id
            or recovered_portfolio_state_digest != ckpt.portfolio_state_digest
        ):
            raise CheckpointIntegrityError(
                "PERSISTENCE_ANCHOR_MISMATCH: recovered DB state digest or last execution ID "
                "does not match checkpoint anchor."
            )

        return ckpt


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointManager",
    "ReplayCheckpoint",
]
