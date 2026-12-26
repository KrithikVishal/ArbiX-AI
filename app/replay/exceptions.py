"""Explicit exception taxonomy for deterministic historical replay (Milestone 10.2a).

Dataset integrity errors from Milestone 10.1 (``DatasetIntegrityError``) are reused
directly from ``app.historical.exceptions`` rather than redefined or wrapped.
"""

from __future__ import annotations

from app.historical.exceptions import DatasetIntegrityError


class ReplayError(Exception):
    """Base exception for deterministic historical replay errors."""


class ReplayConfigError(ReplayError):
    """Raised when replay configuration, limits, timestamps, or fidelity are invalid."""


class ReplayIsolationError(ReplayError):
    """Raised when workspace ownership, permissions, symlinks, hard links, or DB isolation fail."""


class OrderingContradictionError(ReplayError):
    """Raised when event timestamps contradict authoritative within-session capture sequence."""


class ReconstructionFailureError(ReplayError):
    """Raised when L2 book reconstruction fails under the strict gap policy."""


class LookAheadViolationError(ReplayError):
    """Raised when the virtual simulation clock would jump backward or read future data."""


class CheckpointIntegrityError(ReplayError):
    """Raised when a replay checkpoint checksum, schema, or DB anchor check fails."""


class CheckpointCompatibilityError(ReplayError):
    """Raised when a checkpoint does not match the requested replay spec or dataset."""


class ReplayLimitExceededError(ReplayError):
    """Raised when configured event-size, buffer, symbol, or checkpoint limits are exceeded."""


class DeterminismMismatchError(ReplayError):
    """Raised when two runs sharing a replay_spec_id produce different financial digests."""


__all__ = [
    "CheckpointCompatibilityError",
    "CheckpointIntegrityError",
    "DatasetIntegrityError",
    "DeterminismMismatchError",
    "LookAheadViolationError",
    "OrderingContradictionError",
    "ReconstructionFailureError",
    "ReplayConfigError",
    "ReplayError",
    "ReplayIsolationError",
    "ReplayLimitExceededError",
]
