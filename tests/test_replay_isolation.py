"""Adversarial isolation and AST purity tests for app.replay (Milestone 10.2a)."""

from __future__ import annotations

import ast
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.replay import (
    ReplayIsolationError,
    ReplayWorkspace,
    RunManifest,
    expand_protected_db_paths,
    resolve_sqlite_url_path,
)

_SPEC_ID = "c" * 64
_MANIFEST_SHA = "d" * 64


def _make_manifest(run_id: str, spec_id: str = _SPEC_ID) -> RunManifest:
    return RunManifest(
        run_id=run_id,
        replay_spec_id=spec_id,
        dataset_id="ds_iso",
        dataset_manifest_sha256=_MANIFEST_SHA,
        availability_mode="arrival_time",
        fidelity_tier="orderbook_l2_snapshot",
        created_at_utc=datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc),
    )


def test_create_fresh_and_open_for_resume(tmp_path: Path) -> None:
    replay_root = tmp_path / "replays"
    manifest = _make_manifest("run_01")
    paths = ReplayWorkspace.create_fresh(
        replay_root,
        _SPEC_ID,
        "run_01",
        manifest=manifest,
    )
    assert paths.run_dir.is_dir()
    assert paths.checkpoints_dir.is_dir()
    assert paths.manifest_path.is_file()
    assert stat.S_IMODE(paths.run_dir.stat().st_mode) == 0o700

    # Pre-open revalidation succeeds.
    ReplayWorkspace.revalidate(paths)

    # Duplicate exclusive creation fails with RUN_DIRECTORY_EXISTS.
    with pytest.raises(ReplayIsolationError, match="RUN_DIRECTORY_EXISTS"):
        ReplayWorkspace.create_fresh(replay_root, _SPEC_ID, "run_01", manifest=manifest)

    # Resume validates ownership manifest and returns identical inode metadata.
    resumed_paths, resumed_manifest = ReplayWorkspace.open_for_resume(
        replay_root, _SPEC_ID, "run_01"
    )
    assert resumed_paths.run_dir_ino == paths.run_dir_ino
    assert resumed_manifest.run_id == "run_01"
    assert resumed_manifest.replay_spec_id == _SPEC_ID


def test_rejects_invalid_identifiers_and_traversal(tmp_path: Path) -> None:
    replay_root = tmp_path / "replays"
    for bad in ("../escape", "a/b", "run with spaces", ".."):
        with pytest.raises(ReplayIsolationError):
            ReplayWorkspace.create_fresh(replay_root, _SPEC_ID, bad)
        with pytest.raises(ReplayIsolationError):
            ReplayWorkspace.create_fresh(replay_root, bad, "run_01")


def test_rejects_group_or_world_writable_replay_root(tmp_path: Path) -> None:
    replay_root = tmp_path / "replays_insecure"
    replay_root.mkdir(mode=0o777)
    os.chmod(replay_root, 0o777)
    with pytest.raises(ReplayIsolationError, match="INSECURE_DIRECTORY_PERMISSIONS"):
        ReplayWorkspace.create_fresh(replay_root, _SPEC_ID, "run_01")


def test_rejects_symlink_replay_root_and_hard_linked_db(tmp_path: Path) -> None:
    real_root = tmp_path / "real_root"
    real_root.mkdir(mode=0o700)
    os.chmod(real_root, 0o700)
    symlink_root = tmp_path / "symlink_root"
    symlink_root.symlink_to(real_root)
    with pytest.raises(ReplayIsolationError, match="SYMLINK_REJECTED"):
        ReplayWorkspace.create_fresh(symlink_root, _SPEC_ID, "run_01")

    # Hard-link detection on replay.db during revalidate.
    paths = ReplayWorkspace.create_fresh(real_root, _SPEC_ID, "run_02", manifest=_make_manifest("run_02"))
    paths.db_path.write_bytes(b"sqlite")
    extra_link = tmp_path / "hardlink.db"
    os.link(paths.db_path, extra_link)
    with pytest.raises(ReplayIsolationError, match="HARD_LINK_REJECTED"):
        ReplayWorkspace.revalidate(paths)


def test_rejects_protected_db_collision_and_historical_overlap(tmp_path: Path) -> None:
    replay_root = tmp_path / "replays"
    primary_db = tmp_path / "primary.db"
    primary_db.write_bytes(b"primary")
    hist_root = tmp_path / "historical"
    hist_root.mkdir(mode=0o700)

    # Cannot place replay inside historical dataset root.
    with pytest.raises(ReplayIsolationError, match="HISTORICAL_ROOT_COLLISION"):
        ReplayWorkspace.create_fresh(
            hist_root / "replays",
            _SPEC_ID,
            "run_01",
            historical_root=hist_root,
        )

    # Revalidate catches protected DB matching replay.db (including sidecars).
    paths = ReplayWorkspace.create_fresh(replay_root, _SPEC_ID, "run_03")
    with pytest.raises(ReplayIsolationError, match="PROTECTED_PATH_COLLISION"):
        ReplayWorkspace.revalidate(paths, protected_db_paths=[paths.db_path])

    # Sidecar expansion covers -wal, -shm, -journal.
    expanded = expand_protected_db_paths([primary_db])
    names = {p.name for p in expanded}
    assert {"primary.db", "primary.db-wal", "primary.db-shm", "primary.db-journal"} <= names


def test_revalidate_detects_run_dir_inode_replacement(tmp_path: Path) -> None:
    replay_root = tmp_path / "replays"
    paths = ReplayWorkspace.create_fresh(replay_root, _SPEC_ID, "run_inode")
    # Replace run_dir with a fresh directory at the same path (new inode).
    moved = tmp_path / "moved_dir"
    paths.run_dir.rename(moved)
    os.mkdir(paths.run_dir, mode=0o700)
    os.chmod(paths.run_dir, 0o700)
    os.mkdir(paths.checkpoints_dir, mode=0o700)
    os.chmod(paths.checkpoints_dir, 0o700)
    with pytest.raises(ReplayIsolationError, match="DIRECTORY_IDENTITY_CHANGED"):
        ReplayWorkspace.revalidate(paths)


def test_resolve_sqlite_url_path() -> None:
    assert resolve_sqlite_url_path("sqlite:///:memory:") is None
    assert resolve_sqlite_url_path("postgresql://localhost/db") is None
    resolved = resolve_sqlite_url_path("sqlite:///data/arbix_ai.db")
    assert resolved is not None and resolved.name == "arbix_ai.db"


def test_ast_forbids_live_network_dashboard_and_wall_clock_in_core() -> None:
    replay_dir = Path(__file__).resolve().parent.parent / "app" / "replay"
    forbidden_import_prefixes = (
        "app.exchanges",
        "app.dashboard",
        "streamlit",
        "requests",
        "httpx",
        "aiohttp",
        "urllib",
        "socket",
    )
    wall_clock_modules = {"clock.py", "scheduler.py", "source.py"}

    for py_file in sorted(replay_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in forbidden_import_prefixes:
                        assert not alias.name.startswith(prefix), (
                            f"Forbidden import '{alias.name}' in {py_file.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for prefix in forbidden_import_prefixes:
                    assert not node.module.startswith(prefix), (
                        f"Forbidden import-from '{node.module}' in {py_file.name}"
                    )
            if py_file.name in wall_clock_modules and isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in (
                    "now",
                    "utcnow",
                    "time",
                    "uuid4",
                ):
                    if isinstance(func.value, ast.Name) and func.value.id in (
                        "datetime",
                        "time",
                        "uuid",
                    ):
                        raise AssertionError(
                            f"Wall-clock/random call '{func.value.id}.{func.attr}()' "
                            f"forbidden in {py_file.name}"
                        )
