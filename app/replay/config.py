"""Validated configuration, spec identity, and run-manifest models (Milestone 10.2a).

Design invariants:
- ``ReplayLimits`` enforces explicit resource bounds. ``memory_target_bytes`` is a
  benchmark target (256 MiB default), NOT a universal hard OS guarantee.
- ``SyncConfig`` prohibits arbitrary universal defaults:
  - ``max_book_age_seconds`` (finite ``Decimal > 0``) is mandatory for ALL runs.
  - ``max_venue_skew_ms`` (``int >= 0``) is mandatory for cross-exchange runs and
    optional (``None`` allowed) for single-exchange runs.
- ``ReplaySpec.replay_spec_id`` is a deterministic SHA-256 hash over canonical
  configuration inputs (excluding nondeterministic ``run_id`` or wall-clock fields).
- ``RunManifest`` records runtime provenance and ownership metadata separately.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform as _platform
import re
import sqlite3
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Literal

import pydantic
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.data.models import _normalize_utc_timestamp
from app.historical.models import (
    DEFAULT_MAX_ACTIVE_SYMBOLS,
    DEFAULT_MAX_EVENT_BYTES,
    DEFAULT_MAX_REORDER_BUFFER_EVENTS,
    AvailabilityMode,
    FidelityTier,
    validate_dataset_id,
)

REPLAY_ENGINE_VERSION = "1.0.0"
REPLAY_WORKSPACE_KIND: Literal["arbix_replay_v1"] = "arbix_replay_v1"

DEFAULT_MAX_REORDER_WINDOW_MS = 30_000
DEFAULT_MAX_PENDING_INTENTS = 1_000
DEFAULT_MAX_CHECKPOINT_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MEMORY_TARGET_BYTES = 256 * 1024 * 1024  # 256 MiB benchmark target
DEFAULT_MAX_OPEN_PARTITIONS = 64

SUPPORTED_REPLAY_FIDELITY_TIERS: tuple[FidelityTier, ...] = (
    "orderbook_l2_snapshot",
    "orderbook_l2_incremental",
)

L2GapPolicy = Literal["fail_on_gap", "resync_on_snapshot"]
ReplayScope = Literal["single_exchange", "cross_exchange"]

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _to_exact_decimal(value: object, field_name: str) -> Decimal:
    """Parse a finite Decimal strictly, rejecting bool, binary float, NaN, and Infinity."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite Decimal, int, or str, not bool.")
    if isinstance(value, float):
        raise ValueError(
            f"{field_name} must not be a binary float; pass Decimal or exact string."
        )
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str)):
        try:
            dec = Decimal(str(value).strip())
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"{field_name} is not a valid Decimal: {value!r}.") from exc
    else:
        raise ValueError(
            f"{field_name} must be Decimal, int, or str; got {type(value).__name__}."
        )
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite (NaN/Infinity rejected).")
    return dec


def _format_canonical_decimal(value: Decimal) -> str:
    """Format a finite Decimal deterministically without ``-0`` or exponent drift."""
    normalized = value.normalize()
    if normalized == Decimal("0"):
        return "0"
    return format(normalized, "f")


def _validate_sha256_hex(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.match(value):
        raise ValueError(
            f"{field_name} must be a 64-character lowercase hexadecimal SHA-256 digest."
        )
    return value


def _validate_required_utc(value: object) -> datetime:
    if isinstance(value, (bool, int, float)):
        raise ValueError("Timestamps must be timezone-aware UTC datetime or ISO-8601 string.")
    return _normalize_utc_timestamp(value)


class ReplayLimits(BaseModel):
    """Explicit resource limits for deterministic historical replay.

    Memory complexity scales with these configured bounds (NOT a fixed constant
    independent of limits): ``O(max_open_partitions + max_reorder_buffer_events +
    max_active_tie_groups + max_tracked_sessions + max_active_symbols)``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_event_bytes: int = Field(default=DEFAULT_MAX_EVENT_BYTES, ge=1)
    max_reorder_buffer_events: int = Field(default=DEFAULT_MAX_REORDER_BUFFER_EVENTS, ge=1)
    max_reorder_window_ms: int = Field(default=DEFAULT_MAX_REORDER_WINDOW_MS, ge=0)
    max_active_symbols: int = Field(default=DEFAULT_MAX_ACTIVE_SYMBOLS, ge=1)
    max_open_partitions: int = Field(default=DEFAULT_MAX_OPEN_PARTITIONS, ge=1)
    max_pending_intents: int = Field(default=DEFAULT_MAX_PENDING_INTENTS, ge=1)
    max_checkpoint_bytes: int = Field(default=DEFAULT_MAX_CHECKPOINT_BYTES, ge=1)
    max_processing_seconds: float | None = Field(default=None, gt=0)
    memory_target_bytes: int = Field(
        default=DEFAULT_MEMORY_TARGET_BYTES,
        ge=1,
        description="Benchmark target RSS in bytes (not a hard OS guarantee).",
    )

    @field_validator("max_processing_seconds")
    @classmethod
    def validate_finite_processing_seconds(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("max_processing_seconds must be finite.")
        return value


class SyncConfig(BaseModel):
    """Explicit synchronization limits with no arbitrary universal defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_book_age_seconds: Decimal
    max_venue_skew_ms: int | None = Field(default=None, ge=0)

    @field_validator("max_book_age_seconds", mode="before")
    @classmethod
    def validate_max_book_age(cls, value: object) -> Decimal:
        try:
            dec = _to_exact_decimal(value, "max_book_age_seconds")
        except ValueError as exc:
            raise ValueError(f"MISSING_OR_INVALID_MAX_BOOK_AGE: {exc}") from exc
        if dec <= Decimal("0"):
            raise ValueError(
                f"MISSING_OR_INVALID_MAX_BOOK_AGE: must be > 0, got {dec}."
            )
        return dec

    @field_validator("max_venue_skew_ms", mode="before")
    @classmethod
    def validate_max_venue_skew(cls, value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                "MISSING_OR_INVALID_MAX_VENUE_SKEW: max_venue_skew_ms must be a non-negative int."
            )
        if value < 0:
            raise ValueError(
                f"MISSING_OR_INVALID_MAX_VENUE_SKEW: must be >= 0, got {value}."
            )
        return value


class ReplayConfig(BaseModel):
    """Validated user-supplied configuration for a deterministic replay run."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    dataset_id: str
    dataset_manifest_sha256: str
    availability_mode: AvailabilityMode = "arrival_time"
    fidelity_tier: FidelityTier = "orderbook_l2_snapshot"
    l2_gap_policy: L2GapPolicy = "fail_on_gap"
    scope: ReplayScope = "single_exchange"
    exchanges: tuple[str, ...] = ()
    symbols: tuple[str, ...] = ()
    sync: SyncConfig
    limits: ReplayLimits = Field(default_factory=ReplayLimits)

    @field_validator("dataset_id")
    @classmethod
    def val_dataset_id(cls, value: str) -> str:
        return validate_dataset_id(value)

    @field_validator("dataset_manifest_sha256")
    @classmethod
    def val_manifest_sha256(cls, value: str) -> str:
        return _validate_sha256_hex(value, "dataset_manifest_sha256")

    @field_validator("exchanges", mode="before")
    @classmethod
    def normalize_exchanges(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise ValueError("exchanges must be a sequence of exchange identifiers.")
        normalized = sorted({str(item).strip().lower() for item in value if str(item).strip()})
        return tuple(normalized)

    @field_validator("symbols", mode="before")
    @classmethod
    def normalize_symbols(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise ValueError("symbols must be a sequence of trading symbols.")
        normalized = sorted({str(item).strip().upper() for item in value if str(item).strip()})
        return tuple(normalized)

    @model_validator(mode="after")
    def validate_replay_contract(self) -> "ReplayConfig":
        if self.fidelity_tier not in SUPPORTED_REPLAY_FIDELITY_TIERS:
            raise ValueError(
                f"UNSUPPORTED_FIDELITY_TIER: '{self.fidelity_tier}' is not supported for L2 replay. "
                f"Supported tiers: {SUPPORTED_REPLAY_FIDELITY_TIERS}."
            )
        if self.scope == "cross_exchange" and self.sync.max_venue_skew_ms is None:
            raise ValueError(
                "MISSING_OR_INVALID_MAX_VENUE_SKEW: max_venue_skew_ms is mandatory for "
                "cross_exchange replay runs."
            )
        if self.scope == "single_exchange" and len(self.exchanges) > 1:
            raise ValueError(
                "INVALID_SCOPE: multiple exchanges require scope='cross_exchange' "
                "and an explicit max_venue_skew_ms."
            )
        return self

    def to_replay_spec(self, *, engine_version: str = REPLAY_ENGINE_VERSION) -> "ReplaySpec":
        """Build the immutable deterministic ``ReplaySpec`` for this config."""
        return ReplaySpec.from_config(self, engine_version=engine_version)


def _compute_replay_spec_id(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class ReplaySpec(BaseModel):
    """Deterministic replay specification with content-addressed ``replay_spec_id``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    replay_spec_id: str
    engine_version: str = REPLAY_ENGINE_VERSION
    dataset_id: str
    dataset_manifest_sha256: str
    availability_mode: AvailabilityMode
    fidelity_tier: FidelityTier
    l2_gap_policy: L2GapPolicy
    scope: ReplayScope
    exchanges: tuple[str, ...]
    symbols: tuple[str, ...]
    max_book_age_seconds: Decimal
    max_venue_skew_ms: int | None
    limits: ReplayLimits

    @field_validator("replay_spec_id", "dataset_manifest_sha256")
    @classmethod
    def val_hex_digest(cls, value: str, info: object) -> str:
        return _validate_sha256_hex(value, getattr(info, "field_name", "digest"))

    @classmethod
    def from_config(
        cls,
        config: ReplayConfig,
        *,
        engine_version: str = REPLAY_ENGINE_VERSION,
    ) -> "ReplaySpec":
        """Derive a canonical ``ReplaySpec`` and SHA-256 ``replay_spec_id`` from ``config``."""
        canonical_payload: dict[str, object] = {
            "availability_mode": config.availability_mode,
            "dataset_id": config.dataset_id,
            "dataset_manifest_sha256": config.dataset_manifest_sha256,
            "engine_version": engine_version,
            "exchanges": list(config.exchanges),
            "fidelity_tier": config.fidelity_tier,
            "l2_gap_policy": config.l2_gap_policy,
            "limits": config.limits.model_dump(mode="json"),
            "max_book_age_seconds": _format_canonical_decimal(config.sync.max_book_age_seconds),
            "max_venue_skew_ms": config.sync.max_venue_skew_ms,
            "scope": config.scope,
            "symbols": list(config.symbols),
        }
        spec_id = _compute_replay_spec_id(canonical_payload)
        return cls(
            replay_spec_id=spec_id,
            engine_version=engine_version,
            dataset_id=config.dataset_id,
            dataset_manifest_sha256=config.dataset_manifest_sha256,
            availability_mode=config.availability_mode,
            fidelity_tier=config.fidelity_tier,
            l2_gap_policy=config.l2_gap_policy,
            scope=config.scope,
            exchanges=config.exchanges,
            symbols=config.symbols,
            max_book_age_seconds=config.sync.max_book_age_seconds,
            max_venue_skew_ms=config.sync.max_venue_skew_ms,
            limits=config.limits,
        )


class RunManifest(BaseModel):
    """Per-run provenance and ownership marker stored at ``<run_dir>/run_manifest.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    workspace_kind: Literal["arbix_replay_v1"] = REPLAY_WORKSPACE_KIND
    run_id: str
    replay_spec_id: str
    dataset_id: str
    dataset_manifest_sha256: str
    availability_mode: AvailabilityMode
    fidelity_tier: FidelityTier
    created_at_utc: datetime
    python_version: str = Field(default_factory=lambda: sys.version.split()[0])
    sqlite_version: str = Field(default_factory=lambda: sqlite3.sqlite_version)
    pydantic_version: str = Field(default_factory=lambda: pydantic.__version__)
    platform: str = Field(default_factory=lambda: _platform.platform())
    engine_version: str = REPLAY_ENGINE_VERSION
    financial_output_digest: str | None = None

    @field_validator("run_id", "dataset_id")
    @classmethod
    def val_id(cls, value: str) -> str:
        return validate_dataset_id(value)

    @field_validator("replay_spec_id", "dataset_manifest_sha256")
    @classmethod
    def val_required_sha(cls, value: str, info: object) -> str:
        return _validate_sha256_hex(value, getattr(info, "field_name", "digest"))

    @field_validator("financial_output_digest")
    @classmethod
    def val_optional_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_sha256_hex(value, "financial_output_digest")

    @field_validator("created_at_utc", mode="before")
    @classmethod
    def val_created_at(cls, value: object) -> datetime:
        return _validate_required_utc(value)


__all__ = [
    "DEFAULT_MAX_CHECKPOINT_BYTES",
    "DEFAULT_MAX_OPEN_PARTITIONS",
    "DEFAULT_MAX_PENDING_INTENTS",
    "DEFAULT_MAX_REORDER_WINDOW_MS",
    "DEFAULT_MEMORY_TARGET_BYTES",
    "REPLAY_ENGINE_VERSION",
    "REPLAY_WORKSPACE_KIND",
    "SUPPORTED_REPLAY_FIDELITY_TIERS",
    "L2GapPolicy",
    "ReplayConfig",
    "ReplayLimits",
    "ReplayScope",
    "ReplaySpec",
    "RunManifest",
    "SyncConfig",
]
