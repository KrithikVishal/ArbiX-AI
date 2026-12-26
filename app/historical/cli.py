"""Offline CLI for ArbiX AI historical dataset import and validation (Milestone 10.1).

Usage:
    python -m app.historical import --input events.jsonl --output-root data/historical \
        --dataset-id ds-1 --fidelity orderbook_l2_snapshot --availability-mode arrival_time
    python -m app.historical validate --root data/historical --dataset-id ds-1
    python -m app.historical inspect --root data/historical --dataset-id ds-1
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation
from typing import Sequence

from app.historical.exceptions import HistoricalDataError
from app.historical.importer import import_dataset
from app.historical.models import (
    DEFAULT_MAX_ACTIVE_SYMBOLS,
    DEFAULT_MAX_EVENT_BYTES,
    DEFAULT_MAX_EXCHANGE_SKEW_SECONDS,
    DEFAULT_MAX_JSON_FILE_BYTES,
    DEFAULT_MAX_REORDER_BUFFER_EVENTS,
)
from app.historical.store import HistoricalDatasetStore


def _parse_decimal(raw: str) -> Decimal:
    try:
        dec = Decimal(raw)
    except InvalidOperation as exc:
        raise HistoricalDataError(f"INVALID_DECIMAL: '{raw}' is not a valid Decimal.") from exc
    if not dec.is_finite() or dec < Decimal("0"):
        raise HistoricalDataError(f"INVALID_DECIMAL: '{raw}' must be finite and non-negative.")
    return dec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.historical",
        description="Offline historical market-data importer and validator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_imp = sub.add_parser("import", help="Import and validate local JSON/JSONL dataset files.")
    p_imp.add_argument("--input", nargs="+", required=True, help="Input .jsonl or .json files.")
    p_imp.add_argument("--output-root", required=True, help="Root directory for historical datasets.")
    p_imp.add_argument("--dataset-id", required=True, help="Unique dataset identifier.")
    p_imp.add_argument(
        "--fidelity",
        required=True,
        choices=("ohlcv_approx", "trade_replay", "orderbook_l2_snapshot", "orderbook_l2_incremental"),
        help="Explicit dataset fidelity tier.",
    )
    p_imp.add_argument(
        "--availability-mode",
        default="arrival_time",
        choices=("arrival_time", "exchange_time"),
        help="Explicit ordering/availability clock (default: arrival_time).",
    )
    p_imp.add_argument(
        "--validation-mode",
        default="strict",
        choices=("strict", "research_quarantine"),
        help="Validation strictness (default: strict).",
    )
    p_imp.add_argument(
        "--skew-policy",
        default="reject",
        choices=("reject", "flag"),
        help="Action on excessive exchange/ingestion clock skew (default: reject).",
    )
    p_imp.add_argument(
        "--max-skew-seconds",
        default=str(DEFAULT_MAX_EXCHANGE_SKEW_SECONDS),
        help="Maximum allowed exchange vs. ingestion skew in seconds.",
    )
    p_imp.add_argument(
        "--max-event-bytes",
        type=int,
        default=DEFAULT_MAX_EVENT_BYTES,
        help="Maximum raw JSONL record size in bytes.",
    )
    p_imp.add_argument(
        "--max-json-file-bytes",
        type=int,
        default=DEFAULT_MAX_JSON_FILE_BYTES,
        help="Maximum size in bytes for non-streaming .json array input files.",
    )
    p_imp.add_argument(
        "--max-reorder-buffer-events",
        type=int,
        default=DEFAULT_MAX_REORDER_BUFFER_EVENTS,
        help="Maximum retained in-memory event count during bounded ordering.",
    )
    p_imp.add_argument(
        "--max-active-symbols",
        type=int,
        default=DEFAULT_MAX_ACTIVE_SYMBOLS,
        help="Maximum distinct (exchange, symbol) pairs allowed.",
    )

    p_val = sub.add_parser("validate", help="Verify manifest and partition SHA-256 checksums.")
    p_val.add_argument("--root", required=True, help="Historical dataset root directory.")
    p_val.add_argument("--dataset-id", required=True, help="Dataset identifier to verify.")
    p_val.add_argument(
        "--stream-check",
        action="store_true",
        help="Also stream and re-validate every event record.",
    )

    p_ins = sub.add_parser("inspect", help="Print validated dataset manifest as JSON.")
    p_ins.add_argument("--root", required=True, help="Historical dataset root directory.")
    p_ins.add_argument("--dataset-id", required=True, help="Dataset identifier to inspect.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "import":
            manifest, report = import_dataset(
                args.input,
                output_root=args.output_root,
                dataset_id=args.dataset_id,
                fidelity_tier=args.fidelity,
                availability_mode=args.availability_mode,
                validation_mode=args.validation_mode,
                skew_policy=args.skew_policy,
                max_skew_seconds=_parse_decimal(args.max_skew_seconds),
                max_event_bytes=args.max_event_bytes,
                max_json_file_bytes=args.max_json_file_bytes,
                max_reorder_buffer_events=args.max_reorder_buffer_events,
                max_active_symbols=args.max_active_symbols,
            )
            sys.stdout.write(
                json.dumps(
                    {
                        "manifest_sha256": manifest.manifest_sha256,
                        "total_records": manifest.total_records,
                        "partitions": len(manifest.partitions),
                        "conflict_count": report.conflict_count,
                        "quarantined_count": report.quarantined_count,
                        "sequence_gap_count": len(report.sequence_gaps),
                        "clock_skew_count": len(report.clock_skews),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            return 0

        store = HistoricalDatasetStore(args.root)
        if args.command == "validate":
            manifest = store.verify_integrity(args.dataset_id)
            streamed = 0
            if args.stream_check:
                for _ in store.stream_events(args.dataset_id, verify_first=False):
                    streamed += 1
            sys.stdout.write(
                json.dumps(
                    {
                        "dataset_id": manifest.dataset_id,
                        "valid": True,
                        "manifest_sha256": manifest.manifest_sha256,
                        "partitions_verified": len(manifest.partitions),
                        "streamed_records": streamed if args.stream_check else None,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            return 0

        manifest = store.load_manifest(args.dataset_id)
        sys.stdout.write(
            json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        )
        return 0
    except HistoricalDataError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
