"""Immutable Pydantic v2 models for historical market datasets (Milestone 10.1).

Design guarantees:
- Exact finite ``Decimal`` for all prices, quantities, and volumes (rejects ``bool``,
  binary ``float``, ``NaN``, and ``Infinity``).
- Timezone-aware UTC timestamps only (naive datetimes are rejected).
- Distinct fidelity tiers: ``ohlcv_approx``, ``trade_replay``,
  ``orderbook_l2_snapshot``, and ``orderbook_l2_incremental`` (future).
- Explicit ``arrival_time`` and ``exchange_time`` availability modes.
- Collector session identity, ``capture_sequence``, and ``capture_monotonic_ns``
  preserved separately from UTC wall-clock timestamps.
- Cross-exchange timestamps preserved independently per venue.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import PurePosixPath
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.data.models import OrderBookLevel, OrderBookSnapshot, _normalize_utc_timestamp

DATASET_SCHEMA_VERSION = "1.0.0"

_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def validate_dataset_id(dataset_id: str) -> str:
    """Validate dataset_id against a strict safe identifier pattern."""
    if not isinstance(dataset_id, str) or not _DATASET_ID_RE.match(dataset_id):
        raise ValueError(
            f"Invalid dataset_id {dataset_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$ "
            "with no path separators, traversal components, or whitespace."
        )
    if ".." in dataset_id:
        raise ValueError(f"Invalid dataset_id {dataset_id!r}: '..' is not permitted.")
    return dataset_id


def validate_partition_relative_path(relative_path: str) -> str:
    """Validate a manifest partition path as strictly relative with no traversal."""
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("Partition relative_path must be a non-empty string.")
    if "\x00" in relative_path or "\\" in relative_path:
        raise ValueError(f"Invalid partition path {relative_path!r}: NUL or backslash forbidden.")
    if relative_path.startswith("/") or _WINDOWS_DRIVE_RE.match(relative_path):
        raise ValueError(f"Invalid partition path {relative_path!r}: must be relative.")
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or not pure.parts:
        raise ValueError(f"Invalid partition path {relative_path!r}: must be relative.")
    for part in pure.parts:
        if part in ("", ".", ".."):
            raise ValueError(
                f"Invalid partition path {relative_path!r}: traversal component '{part}' forbidden."
            )
    if not relative_path.endswith(".jsonl.gz"):
        raise ValueError(
            f"Invalid partition path {relative_path!r}: must end with '.jsonl.gz'."
        )
    return relative_path


FidelityTier = Literal[
    "ohlcv_approx",
    "trade_replay",
    "orderbook_l2_snapshot",
    "orderbook_l2_incremental",
]

AvailabilityMode = Literal["arrival_time", "exchange_time"]
ValidationMode = Literal["strict", "research_quarantine"]
SkewPolicy = Literal["reject", "flag"]

DEFAULT_MAX_EVENT_BYTES = 1 * 1024 * 1024  # 1 MiB
DEFAULT_MAX_JSON_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB hard cap for non-streaming .json arrays
DEFAULT_MAX_REORDER_BUFFER_EVENTS = 10_000
DEFAULT_MAX_ACTIVE_SYMBOLS = 200
DEFAULT_MAX_EXCHANGE_SKEW_SECONDS = Decimal("5")

GZIP_RESUME_STRATEGY_NOTE = (
    "Ordinary gzip (.jsonl.gz) partitions are sequentially readable only; random seeking "
    "via a decompressed line index is not supported. Deterministic resume requires "
    "replay-from-partition-start or future chunked/block-indexed compression."
)

FIDELITY_LIMITATIONS: dict[FidelityTier, tuple[str, ...]] = {
    "ohlcv_approx": (
        "OHLCV candles cannot establish bid/ask spreads, order-book depth, slippage, "
        "partial fills, or realistic triangular/cross-exchange arbitrage execution.",
        "Intra-bar ordering (high vs. low) is unknown.",
    ),
    "trade_replay": (
        "Historical trades record executed prints only; resting order-book depth and "
        "unprinted liquidity at decision time are unobserved.",
        "Cannot prove hypothetical orders would have filled without moving the market.",
    ),
    "orderbook_l2_snapshot": (
        "Snapshot-only L2 data is NOT a complete reconstruction of intervening market "
        "activity; trades, additions, and cancellations between snapshots are unobserved.",
        "Cross-exchange snapshots preserve independent venue timestamps and do not "
        "prove simultaneous execution availability.",
    ),
    "orderbook_l2_incremental": (
        "Incremental L2 deltas require a baseline snapshot and contiguous exchange "
        "sequence IDs; any sequence gap invalidates the book until resynchronized.",
    ),
}


def _to_exact_decimal(value: object, field_name: str) -> Decimal:
    """Parse finite Decimal strictly, rejecting bool and binary float."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite Decimal string or int, not bool.")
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


def _normalize_optional_utc(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, float):
        raise ValueError("Float timestamps are rejected in historical models; use ISO-8601 UTC string.")
    return _normalize_utc_timestamp(value)


def _normalize_required_utc(value: object) -> datetime:
    if isinstance(value, float):
        raise ValueError("Float timestamps are rejected in historical models; use ISO-8601 UTC string.")
    return _normalize_utc_timestamp(value)


def _canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_event_payload_sha256(event: "HistoricalEvent") -> str:
    """Compute deterministic SHA-256 over the canonical exact-Decimal JSON payload."""
    return hashlib.sha256(_canonical_json_bytes(event.model_dump(mode="json"))).hexdigest()


class _HistoricalEventBase(BaseModel):
    """Shared identity, timestamp, and collector-session provenance fields."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    exchange: str = Field(..., min_length=1, max_length=64)
    symbol: str = Field(..., min_length=3, max_length=64)
    exchange_timestamp_utc: datetime | None = None
    ingestion_timestamp_utc: datetime | None = None
    collector_session_id: str | None = Field(default=None, min_length=1, max_length=128)
    capture_sequence: int | None = Field(default=None, ge=1)
    capture_monotonic_ns: int | None = Field(default=None, ge=0)
    sequence_id: int | None = Field(default=None, ge=0)

    @field_validator("exchange")
    @classmethod
    def norm_exchange(cls, value: str) -> str:
        return value.lower()

    @field_validator("symbol")
    @classmethod
    def norm_symbol(cls, value: str) -> str:
        norm = value.upper()
        if "/" not in norm:
            raise ValueError(f"Symbol '{value}' must be in BASE/QUOTE format.")
        return norm

    @field_validator("exchange_timestamp_utc", "ingestion_timestamp_utc", mode="before")
    @classmethod
    def val_opt_utc(cls, value: object) -> datetime | None:
        return _normalize_optional_utc(value)

    @model_validator(mode="after")
    def validate_session_fields(self) -> "_HistoricalEventBase":
        if self.exchange_timestamp_utc is None and self.ingestion_timestamp_utc is None:
            raise ValueError(
                "At least one of exchange_timestamp_utc or ingestion_timestamp_utc is required."
            )
        if self.capture_sequence is not None and self.collector_session_id is None:
            raise ValueError(
                "capture_sequence requires collector_session_id (sequence is only valid within a session)."
            )
        if self.capture_monotonic_ns is not None and self.collector_session_id is None:
            raise ValueError(
                "capture_monotonic_ns requires collector_session_id."
            )
        return self


class CandleRecord(_HistoricalEventBase):
    """Historical OHLCV candle (``ohlcv_approx`` fidelity tier only)."""

    event_type: Literal["candle"] = "candle"
    timeframe: str = Field(..., min_length=2, max_length=16)
    open_time_utc: datetime
    close_time_utc: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal

    @field_validator("open_time_utc", "close_time_utc", mode="before")
    @classmethod
    def val_candle_utc(cls, value: object) -> datetime:
        return _normalize_required_utc(value)

    @field_validator("open", "high", "low", "close", mode="before")
    @classmethod
    def val_pos_price(cls, value: object, info: object) -> Decimal:
        dec = _to_exact_decimal(value, getattr(info, "field_name", "price"))
        if dec <= Decimal("0"):
            raise ValueError(f"Candle price must be positive, got {dec}.")
        return dec

    @field_validator("volume", mode="before")
    @classmethod
    def val_volume(cls, value: object) -> Decimal:
        dec = _to_exact_decimal(value, "volume")
        if dec < Decimal("0"):
            raise ValueError(f"Candle volume cannot be negative, got {dec}.")
        return dec

    @model_validator(mode="after")
    def validate_ohlc_bounds(self) -> "CandleRecord":
        if self.close_time_utc < self.open_time_utc:
            raise ValueError("close_time_utc cannot precede open_time_utc.")
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("Candle high must be >= open, close, and low.")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("Candle low must be <= open, close, and high.")
        return self


class TradeRecord(_HistoricalEventBase):
    """Historical executed trade print (``trade_replay`` fidelity tier)."""

    event_type: Literal["trade"] = "trade"
    trade_id: str | None = Field(default=None, min_length=1, max_length=128)
    side: Literal["buy", "sell", "unknown"] = "unknown"
    price: Decimal
    quantity: Decimal

    @field_validator("price", "quantity", mode="before")
    @classmethod
    def val_pos_dec(cls, value: object, info: object) -> Decimal:
        dec = _to_exact_decimal(value, getattr(info, "field_name", "value"))
        if dec <= Decimal("0"):
            raise ValueError(f"{getattr(info, 'field_name', 'value')} must be positive, got {dec}.")
        return dec


class HistoricalOrderBookSnapshotEvent(_HistoricalEventBase):
    """Discrete L2 order-book snapshot (``orderbook_l2_snapshot`` fidelity tier).

    Snapshot-only data does NOT represent continuous market activity between snapshots.
    """

    event_type: Literal["orderbook_snapshot"] = "orderbook_snapshot"
    spot_verified: bool = False
    bids: tuple[OrderBookLevel, ...] = ()
    asks: tuple[OrderBookLevel, ...] = ()

    @field_validator("bids", "asks", mode="before")
    @classmethod
    def coerce_exact_levels(cls, value: object) -> list[OrderBookLevel]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("Order book side must be a sequence of price levels.")
        coerced: list[OrderBookLevel] = []
        for entry in value:
            if isinstance(entry, OrderBookLevel):
                coerced.append(entry)
            elif isinstance(entry, dict):
                p = _to_exact_decimal(entry.get("price"), "price")
                q = _to_exact_decimal(entry.get("quantity"), "quantity")
                coerced.append(OrderBookLevel(price=p, quantity=q))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                p = _to_exact_decimal(entry[0], "price")
                q = _to_exact_decimal(entry[1], "quantity")
                coerced.append(OrderBookLevel(price=p, quantity=q))
            else:
                raise ValueError(f"Invalid order book level entry: {entry!r}.")
        return coerced

    @model_validator(mode="after")
    def validate_not_crossed(self) -> "HistoricalOrderBookSnapshotEvent":
        if self.bids and self.asks:
            best_bid = max(level.price for level in self.bids)
            best_ask = min(level.price for level in self.asks)
            if best_bid >= best_ask:
                raise ValueError(
                    f"Crossed order book detected for {self.exchange} {self.symbol}: "
                    f"best_bid ({best_bid}) >= best_ask ({best_ask})."
                )
        return self

    def to_order_book_snapshot(self, *, timestamp_mode: AvailabilityMode) -> OrderBookSnapshot:
        """Convert to existing ``OrderBookSnapshot`` using the chosen explicit clock."""
        ts = (
            self.ingestion_timestamp_utc
            if timestamp_mode == "arrival_time"
            else self.exchange_timestamp_utc
        )
        if ts is None:
            raise ValueError(
                f"Cannot convert snapshot using '{timestamp_mode}' because that timestamp is missing."
            )
        return OrderBookSnapshot(
            exchange=self.exchange,
            symbol=self.symbol,
            bids=self.bids,
            asks=self.asks,
            timestamp=ts,
        )


class IncrementalOrderBookDeltaEvent(_HistoricalEventBase):
    """Future-use incremental L2 delta model (``orderbook_l2_incremental`` tier).

    Modeled separately so snapshot-only datasets are never conflated with
    sequenced incremental book reconstruction.
    """

    event_type: Literal["orderbook_delta"] = "orderbook_delta"
    first_update_id: int = Field(..., ge=0)
    final_update_id: int = Field(..., ge=0)
    prev_final_update_id: int | None = Field(default=None, ge=0)
    bid_updates: tuple[OrderBookLevel, ...] = ()
    ask_updates: tuple[OrderBookLevel, ...] = ()

    @model_validator(mode="after")
    def validate_update_ids(self) -> "IncrementalOrderBookDeltaEvent":
        if self.final_update_id < self.first_update_id:
            raise ValueError("final_update_id must be >= first_update_id.")
        return self


HistoricalEvent = Union[
    CandleRecord,
    TradeRecord,
    HistoricalOrderBookSnapshotEvent,
    IncrementalOrderBookDeltaEvent,
]


class SequenceGapRecord(BaseModel):
    """Explicit record of a detected sequence-ID discontinuity (never silently filled)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange: str
    symbol: str
    expected_sequence_id: int = Field(..., ge=0)
    actual_sequence_id: int = Field(..., ge=0)
    previous_timestamp_utc: datetime | None = None
    current_timestamp_utc: datetime | None = None


class ClockSkewRecord(BaseModel):
    """Explicit record of exchange-vs-ingestion clock skew exceeding threshold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange: str
    symbol: str
    exchange_timestamp_utc: datetime
    ingestion_timestamp_utc: datetime
    skew_seconds: Decimal
    direction: Literal["exchange_ahead", "exchange_behind"]


class ConflictRecord(BaseModel):
    """Diagnostic record for two events sharing identity with different payloads."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    identity_key: str
    first_payload_sha256: str
    conflicting_payload_sha256: str
    action: Literal["quarantined_both", "rejected"]


class OverlappingSessionWarning(BaseModel):
    """Warning when two collector sessions overlap in wall-clock ingestion time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_a: str
    session_b: str
    overlap_start_utc: datetime
    overlap_end_utc: datetime
    note: str = (
        "Capture sequences are authoritative only within a single collector session; "
        "ordering across overlapping sessions uses wall-clock timestamps and payload hash tie-breaks."
    )


class DataQualityReport(BaseModel):
    """Comprehensive deterministic data-quality diagnostics for an imported dataset.

    ``stale_book_count`` is ``None`` when ``stale_book_check_status == 'unavailable'``
    so offline imports never report a misleading zero for an unperformed check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str
    validation_mode: ValidationMode
    availability_mode: AvailabilityMode
    fidelity_tier: FidelityTier
    total_input_records: int = Field(..., ge=0)
    accepted_records: int = Field(..., ge=0)
    rejected_records: int = Field(default=0, ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    conflict_count: int = Field(default=0, ge=0)
    quarantined_count: int = Field(default=0, ge=0)
    out_of_order_count: int = Field(default=0, ge=0)
    stale_book_check_status: Literal["unavailable", "performed"] = "unavailable"
    stale_book_count: int | None = Field(default=None, ge=0)
    crossed_book_count: int = Field(default=0, ge=0)
    missing_timestamp_count: int = Field(default=0, ge=0)
    malformed_record_count: int = Field(default=0, ge=0)
    conflicts: tuple[ConflictRecord, ...] = ()
    sequence_gaps: tuple[SequenceGapRecord, ...] = ()
    clock_skews: tuple[ClockSkewRecord, ...] = ()
    overlapping_sessions: tuple[OverlappingSessionWarning, ...] = ()
    notes: tuple[str, ...] = ()

    @field_validator("dataset_id")
    @classmethod
    def val_report_dataset_id(cls, value: str) -> str:
        return validate_dataset_id(value)

    @model_validator(mode="after")
    def validate_accounting_invariants(self) -> "DataQualityReport":
        accounted = (
            self.accepted_records
            + self.rejected_records
            + self.duplicate_count
            + self.quarantined_count
        )
        if accounted != self.total_input_records:
            raise ValueError(
                f"Quality counter reconciliation mismatch: "
                f"accepted({self.accepted_records}) + rejected({self.rejected_records}) + "
                f"duplicate({self.duplicate_count}) + quarantined({self.quarantined_count}) "
                f"= {accounted} != total_input_records({self.total_input_records})."
            )
        if self.stale_book_check_status == "unavailable" and self.stale_book_count is not None:
            raise ValueError(
                "stale_book_count must be None when stale_book_check_status is 'unavailable'."
            )
        if self.stale_book_check_status == "performed" and self.stale_book_count is None:
            raise ValueError(
                "stale_book_count must be an integer when stale_book_check_status is 'performed'."
            )
        return self


class PartitionManifestEntry(BaseModel):
    """Metadata and integrity hash for a single gzip JSONL partition file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    relative_path: str = Field(..., min_length=1)
    exchange: str = Field(..., min_length=1)
    symbol: str = Field(..., min_length=3)
    partition_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    record_count: int = Field(..., ge=0)
    first_timestamp_utc: datetime
    last_timestamp_utc: datetime
    compressed_bytes: int = Field(..., ge=0)
    sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")

    @field_validator("relative_path")
    @classmethod
    def val_rel_path(cls, value: str) -> str:
        return validate_partition_relative_path(value)

    @field_validator("first_timestamp_utc", "last_timestamp_utc", mode="before")
    @classmethod
    def val_part_utc(cls, value: object) -> datetime:
        return _normalize_required_utc(value)


class DatasetManifest(BaseModel):
    """Canonical immutable manifest describing a validated historical dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = DATASET_SCHEMA_VERSION
    dataset_id: str = Field(..., min_length=1, max_length=128)
    fidelity_tier: FidelityTier
    availability_mode: AvailabilityMode
    validation_mode: ValidationMode
    skew_policy: SkewPolicy
    exchanges: tuple[str, ...] = ()
    symbols: tuple[str, ...] = ()
    collector_sessions: tuple[str, ...] = ()
    start_timestamp_utc: datetime
    end_timestamp_utc: datetime
    total_records: int = Field(..., ge=0)
    partitions: tuple[PartitionManifestEntry, ...] = ()
    gzip_resume_strategy: str = GZIP_RESUME_STRATEGY_NOTE
    limitations: tuple[str, ...] = ()
    manifest_sha256: str = Field(default="", description="SHA-256 over canonical manifest body excluding this field.")

    @field_validator("dataset_id")
    @classmethod
    def val_manifest_dataset_id(cls, value: str) -> str:
        return validate_dataset_id(value)

    @field_validator("start_timestamp_utc", "end_timestamp_utc", mode="before")
    @classmethod
    def val_manifest_utc(cls, value: object) -> datetime:
        return _normalize_required_utc(value)

    def compute_canonical_sha256(self) -> str:
        """Compute deterministic SHA-256 excluding ``manifest_sha256``."""
        data = self.model_dump(mode="json")
        data.pop("manifest_sha256", None)
        return hashlib.sha256(_canonical_json_bytes(data)).hexdigest()
