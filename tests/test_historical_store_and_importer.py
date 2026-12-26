"""Tests for offline importer, deterministic gzip JSONL store, SHA-256 checks, and streaming."""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from app.historical import (
    DatasetIntegrityError,
    DatasetLimitExceededError,
    HistoricalDatasetStore,
    import_dataset,
)


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def _sample_records() -> list[dict[str, object]]:
    return [
        {
            "event_type": "orderbook_snapshot",
            "exchange": "binance",
            "symbol": "BTC/USDT",
            "exchange_timestamp_utc": "2026-09-01T12:00:00+00:00",
            "ingestion_timestamp_utc": "2026-09-01T12:00:00.200000+00:00",
            "collector_session_id": "sess-1",
            "capture_sequence": 1,
            "capture_monotonic_ns": 1000,
            "sequence_id": 101,
            "spot_verified": True,
            "bids": [{"price": "60000.12345678", "quantity": "1.25000000"}],
            "asks": [{"price": "60001.87654321", "quantity": "0.75000000"}],
        },
        {
            "event_type": "orderbook_snapshot",
            "exchange": "kraken",
            "symbol": "BTC/USDT",
            "exchange_timestamp_utc": "2026-09-01T12:00:00.100000+00:00",
            "ingestion_timestamp_utc": "2026-09-01T12:00:00.400000+00:00",
            "collector_session_id": "sess-1",
            "capture_sequence": 2,
            "capture_monotonic_ns": 2000,
            "sequence_id": 201,
            "spot_verified": True,
            "bids": [{"price": "60002.00000001", "quantity": "0.50000000"}],
            "asks": [{"price": "60003.00000002", "quantity": "0.90000000"}],
        },
    ]


def test_deterministic_import_round_trip_and_metadata_index(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "events.jsonl", _sample_records())
    root_a = tmp_path / "store_a"
    root_b = tmp_path / "store_b"

    man_a, rep_a = import_dataset(
        [src],
        output_root=root_a,
        dataset_id="ds-det",
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
    )
    man_b, _ = import_dataset(
        [src],
        output_root=root_b,
        dataset_id="ds-det",
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
    )

    assert man_a.manifest_sha256 == man_b.manifest_sha256
    assert [p.sha256 for p in man_a.partitions] == [p.sha256 for p in man_b.partitions]
    assert rep_a.accepted_records == 2
    assert "NOT a complete reconstruction" in " ".join(man_a.limitations)
    assert "sequentially readable" in man_a.gzip_resume_strategy

    # Verify streaming round-trip preserves exact Decimal values and independent venue timestamps.
    store = HistoricalDatasetStore(root_a)
    streamed = list(store.stream_events("ds-det"))
    assert len(streamed) == 2
    assert streamed[0].exchange == "binance"
    assert streamed[0].bids[0].price == Decimal("60000.12345678")  # type: ignore[union-attr]
    assert streamed[1].exchange == "kraken"
    assert streamed[1].bids[0].price == Decimal("60002.00000001")  # type: ignore[union-attr]
    assert streamed[0].exchange_timestamp_utc != streamed[1].exchange_timestamp_utc

    # Verify lightweight SQLite metadata index contains metadata only (no bulk event blobs).
    idx_path = root_a / "ds-det" / "index.sqlite"
    conn = sqlite3.connect(str(idx_path))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == {"dataset_metadata", "partitions"}
        assert conn.execute("SELECT COUNT(*) FROM partitions").fetchone()[0] == 2
    finally:
        conn.close()


def test_corrupted_partition_tampered_manifest_and_event_size_limit(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "events.jsonl", _sample_records())
    root = tmp_path / "store"
    manifest, _ = import_dataset(
        [src],
        output_root=root,
        dataset_id="ds-check",
        fidelity_tier="orderbook_l2_snapshot",
    )

    store = HistoricalDatasetStore(root)
    # Tamper partition file.
    part_path = root / "ds-check" / manifest.partitions[0].relative_path
    part_path.write_bytes(part_path.read_bytes() + b"corrupt")
    with pytest.raises(DatasetIntegrityError, match="PARTITION_SIZE_MISMATCH|PARTITION_CHECKSUM_MISMATCH"):
        list(store.stream_events("ds-check"))

    # Tamper manifest.json directly.
    man_path = root / "ds-check" / "manifest.json"
    man_data = json.loads(man_path.read_text(encoding="utf-8"))
    man_data["total_records"] = 999
    man_path.write_text(json.dumps(man_data), encoding="utf-8")
    with pytest.raises(DatasetIntegrityError, match="MANIFEST_CHECKSUM_MISMATCH"):
        store.verify_integrity("ds-check")

    # Enforce max_event_bytes on import.
    with pytest.raises(DatasetLimitExceededError, match="EVENT_TOO_LARGE"):
        import_dataset(
            [src],
            output_root=tmp_path / "store_tiny",
            dataset_id="ds-tiny",
            fidelity_tier="orderbook_l2_snapshot",
            max_event_bytes=32,
        )


@pytest.mark.parametrize(
    "bad_id",
    ["../evil", "a/b", "/abs/path", "a\\b", "..", ".", "has space", "ds..name"],
)
def test_adversarial_dataset_ids_rejected(tmp_path: Path, bad_id: str) -> None:
    store = HistoricalDatasetStore(tmp_path / "store")
    with pytest.raises(DatasetIntegrityError, match="INVALID_DATASET_ID"):
        store.dataset_path(bad_id)


def test_adversarial_manifest_paths_and_json_size_limit(tmp_path: Path) -> None:
    src = _write_jsonl(tmp_path / "events.jsonl", _sample_records())
    root = tmp_path / "store"
    import_dataset(
        [src],
        output_root=root,
        dataset_id="ds",
        fidelity_tier="orderbook_l2_snapshot",
    )

    store = HistoricalDatasetStore(root)

    # 1. ../ manifest relative_path rejected.
    man_path = root / "ds" / "manifest.json"
    tampered = json.loads(man_path.read_text(encoding="utf-8"))
    tampered["partitions"][0]["relative_path"] = "../ds-evil/p.jsonl.gz"
    man_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(DatasetIntegrityError, match="MANIFEST_SCHEMA_INVALID"):
        store.load_manifest("ds")

    # 2. Non-streaming .json array exceeding max_json_file_bytes rejected BEFORE parse.
    big_json = tmp_path / "array.json"
    big_json.write_text(json.dumps(_sample_records()), encoding="utf-8")
    with pytest.raises(DatasetLimitExceededError, match="JSON_FILE_TOO_LARGE"):
        import_dataset(
            [big_json],
            output_root=tmp_path / "store_json_lim",
            dataset_id="ds-json-lim",
            fidelity_tier="orderbook_l2_snapshot",
            max_json_file_bytes=64,
        )


def test_symlink_escapes_integration(tmp_path: Path) -> None:
    import os

    from app.historical.fs_security import can_create_symlink

    if not can_create_symlink(tmp_path):
        pytest.skip(
            "Current OS account lacks symlink creation privilege "
            "(e.g., Windows WinError 1314); covered by mocked metadata test "
            "test_symlink_or_reparse_point_rejection_mocked."
        )

    src = _write_jsonl(tmp_path / "events.jsonl", _sample_records())
    root = tmp_path / "store"
    manifest, _ = import_dataset(
        [src],
        output_root=root,
        dataset_id="ds",
        fidelity_tier="orderbook_l2_snapshot",
    )
    store = HistoricalDatasetStore(root)

    # Sibling-prefix directory cannot be opened via symlink inside ds.
    sibling = root / "ds-evil"
    sibling.mkdir()
    secret_part = sibling / "secret.jsonl.gz"
    secret_part.write_bytes(b"secret")

    # Replace real partition file with symlink -> rejected.
    part_path = root / "ds" / manifest.partitions[0].relative_path
    part_path.unlink()
    os.symlink(secret_part, part_path)
    with pytest.raises(DatasetIntegrityError, match="SYMLINK_REJECTED"):
        store.verify_integrity("ds")

    # Symlinked dataset directory -> rejected.
    link_ds = root / "ds-link"
    os.symlink(sibling, link_ds)
    with pytest.raises(DatasetIntegrityError, match="SYMLINK_REJECTED"):
        store.load_manifest("ds-link")


def test_symlink_or_reparse_point_rejection_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.historical.store as store_mod

    src = _write_jsonl(tmp_path / "events.jsonl", _sample_records())
    root = tmp_path / "store"
    manifest, _ = import_dataset(
        [src],
        output_root=root,
        dataset_id="ds-mock",
        fidelity_tier="orderbook_l2_snapshot",
    )
    store = HistoricalDatasetStore(root)
    part_rel = manifest.partitions[0].relative_path
    flagged_part = root / "ds-mock" / part_rel

    # Mock reparse-point/symlink detection on the partition file.
    monkeypatch.setattr(store_mod, "is_reparse_or_symlink", lambda p: Path(p) == flagged_part)
    with pytest.raises(DatasetIntegrityError, match="SYMLINK_REJECTED"):
        store.verify_integrity("ds-mock")

    # Mock reparse-point/symlink detection on the dataset directory itself.
    ds_dir = root / "ds-mock"
    monkeypatch.setattr(store_mod, "is_reparse_or_symlink", lambda p: Path(p) == ds_dir)
    with pytest.raises(DatasetIntegrityError, match="SYMLINK_REJECTED"):
        store.load_manifest("ds-mock")


def test_symbol_encoding_is_collision_free_and_deterministic(tmp_path: Path) -> None:
    recs = [
        {
            "event_type": "orderbook_snapshot",
            "exchange": "binance",
            "symbol": "A/B_C",
            "ingestion_timestamp_utc": "2026-09-01T12:00:00+00:00",
            "bids": [{"price": "10", "quantity": "1"}],
            "asks": [{"price": "11", "quantity": "1"}],
        },
        {
            "event_type": "orderbook_snapshot",
            "exchange": "binance",
            "symbol": "A_B/C",
            "ingestion_timestamp_utc": "2026-09-01T12:00:01+00:00",
            "bids": [{"price": "20", "quantity": "1"}],
            "asks": [{"price": "21", "quantity": "1"}],
        },
    ]
    src = _write_jsonl(tmp_path / "collide.jsonl", recs)
    man_a, _ = import_dataset(
        [src],
        output_root=tmp_path / "s1",
        dataset_id="ds-col",
        fidelity_tier="orderbook_l2_snapshot",
    )
    man_b, _ = import_dataset(
        [src],
        output_root=tmp_path / "s2",
        dataset_id="ds-col",
        fidelity_tier="orderbook_l2_snapshot",
    )
    paths_a = [p.relative_path for p in man_a.partitions]
    paths_b = [p.relative_path for p in man_b.partitions]
    assert len(paths_a) == 2
    assert len(set(paths_a)) == 2
    assert paths_a == paths_b
    assert man_a.manifest_sha256 == man_b.manifest_sha256
    assert any("A_2f_B_5f_C" in p for p in paths_a)
    assert any("A_5f_B_2f_C" in p for p in paths_a)

    streamed = list(HistoricalDatasetStore(tmp_path / "s1").stream_events("ds-col"))
    assert {e.symbol for e in streamed} == {"A/B_C", "A_B/C"}


@pytest.mark.parametrize(
    "bad_exchange",
    ["../evil", "bin/ance", "bin\\ance", "bad exchange", "a..b", ".hidden"],
)
def test_exchange_path_manipulation_rejected(tmp_path: Path, bad_exchange: str) -> None:
    from app.historical.store import _validate_exchange_component

    with pytest.raises(DatasetIntegrityError, match="INVALID_EXCHANGE_ID"):
        _validate_exchange_component(bad_exchange)


def test_duplicate_partition_destination_fails_before_mkdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.historical.store as store_mod

    src = _write_jsonl(tmp_path / "dup_part.jsonl", _sample_records())
    monkeypatch.setattr(store_mod, "_safe_symbol_dirname", lambda _sym: "SAME_DIR")

    recs = [
        {
            "event_type": "orderbook_snapshot",
            "exchange": "binance",
            "symbol": "BTC/USDT",
            "ingestion_timestamp_utc": "2026-09-01T12:00:00+00:00",
            "bids": [{"price": "10", "quantity": "1"}],
            "asks": [{"price": "11", "quantity": "1"}],
        },
        {
            "event_type": "orderbook_snapshot",
            "exchange": "binance",
            "symbol": "ETH/USDT",
            "ingestion_timestamp_utc": "2026-09-01T12:00:01+00:00",
            "bids": [{"price": "20", "quantity": "1"}],
            "asks": [{"price": "21", "quantity": "1"}],
        },
    ]
    src2 = _write_jsonl(tmp_path / "dup_part2.jsonl", recs)
    out_root = tmp_path / "out_col"
    with pytest.raises(DatasetIntegrityError, match="PARTITION_PATH_COLLISION"):
        import_dataset(
            [src2],
            output_root=out_root,
            dataset_id="ds-dup-dest",
            fidelity_tier="orderbook_l2_snapshot",
        )
    assert not (out_root / "ds-dup-dest").exists()
    _ = src
