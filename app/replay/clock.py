"""Deterministic virtual UTC simulation clock for historical replay (Milestone 10.2a).

Guarantees:
- Timezone-aware UTC timestamps only (naive datetimes, booleans, ints, and floats rejected).
- Strictly monotonic progression: equal timestamps are valid no-ops; any backward jump
  raises ``LookAheadViolationError``.
- Zero reads from wall-clock APIs (``datetime.now()``, ``datetime.utcnow()``, ``time.time()``).
"""

from __future__ import annotations

from datetime import datetime

from app.data.models import _normalize_utc_timestamp
from app.replay.exceptions import LookAheadViolationError


def _parse_strict_utc(value: object, context: str) -> datetime:
    if isinstance(value, (bool, int, float)):
        raise LookAheadViolationError(
            f"INVALID_CLOCK_TIMESTAMP: {context} must be a timezone-aware UTC datetime or "
            f"ISO-8601 string, got {type(value).__name__}."
        )
    try:
        return _normalize_utc_timestamp(value)
    except ValueError as exc:
        raise LookAheadViolationError(
            f"INVALID_CLOCK_TIMESTAMP: {context} is not a valid UTC timestamp ({exc})."
        ) from exc


class SimulationClock:
    """Strictly monotonic virtual UTC clock with zero wall-clock dependencies."""

    def __init__(self, initial_time: datetime | str | None = None) -> None:
        self._current: datetime | None = (
            _parse_strict_utc(initial_time, "initial_time")
            if initial_time is not None
            else None
        )

    @property
    def is_initialized(self) -> bool:
        """Return True once the clock has been positioned at a UTC timestamp."""
        return self._current is not None

    def now(self) -> datetime:
        """Return the current virtual UTC timestamp.

        Raises ``LookAheadViolationError`` if the clock has not yet been initialized.
        """
        if self._current is None:
            raise LookAheadViolationError(
                "CLOCK_UNINITIALIZED: SimulationClock.now() called before initialization."
            )
        return self._current

    def advance_to(self, target_ts: datetime | str) -> datetime:
        """Advance the virtual clock to ``target_ts``.

        Equal timestamps are valid no-ops. Backward jumps raise ``LookAheadViolationError``.
        """
        target = _parse_strict_utc(target_ts, "target_ts")
        if self._current is not None and target < self._current:
            raise LookAheadViolationError(
                f"CLOCK_BACKWARD_JUMP: cannot move simulation clock backward from "
                f"{self._current.isoformat()} to {target.isoformat()}."
            )
        self._current = target
        return self._current


__all__ = ["SimulationClock"]
