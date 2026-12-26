"""Adversarial isolation and AST purity tests for app.replay (Milestone 10.2a)."""

from __future__ import annotations

import ast
import os
import stat
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.historical.fs_security import (
    IS_WINDOWS,
    can_create_symlink,
    create_private_dir,
    windows_current_user_sid,
    windows_inspect_path_security,
    windows_verify_owner_and_private_dacl,
)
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
    if IS_WINDOWS:
        # Windows reports st_mode as 0o777; assert the real NTFS owner SID and protected DACL.
        windows_verify_owner_and_private_dacl(
            paths.run_dir, is_dir=True, error_cls=AssertionError
        )
        owner_sid, aces = windows_inspect_path_security(paths.run_dir)
        current_sid = windows_current_user_sid()
        assert owner_sid == current_sid
        assert aces is not None
        assert {sid for sid, _mask in aces} <= {current_sid, "S-1-5-18", "S-1-5-32-544"}
    else:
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


@pytest.mark.skipif(
    IS_WINDOWS,
    reason=(
        "POSIX permission bits (0o777) are not Windows ACLs; see "
        "test_windows_rejects_untrusted_dacl_replay_root."
    ),
)
def test_rejects_group_or_world_writable_replay_root(tmp_path: Path) -> None:
    replay_root = tmp_path / "replays_insecure"
    replay_root.mkdir(mode=0o777)
    os.chmod(replay_root, 0o777)
    with pytest.raises(ReplayIsolationError, match="INSECURE_DIRECTORY_PERMISSIONS"):
        ReplayWorkspace.create_fresh(replay_root, _SPEC_ID, "run_01")


@pytest.mark.skipif(not IS_WINDOWS, reason="Windows DACL enforcement test.")
def test_windows_rejects_untrusted_dacl_replay_root(tmp_path: Path) -> None:
    replay_root = tmp_path / "replays_world_writable_win"
    create_private_dir(replay_root)
    # Explicitly grant Everyone (S-1-1-0) modify access via native Windows icacls.
    subprocess.run(
        ["icacls", str(replay_root), "/grant", "*S-1-1-0:(OI)(CI)M"],
        check=True,
        capture_output=True,
        text=True,
    )
    with pytest.raises(ReplayIsolationError, match="INSECURE_DIRECTORY_PERMISSIONS"):
        ReplayWorkspace.create_fresh(replay_root, _SPEC_ID, "run_01")


@pytest.mark.skipif(not IS_WINDOWS, reason="Windows NULL DACL enforcement test.")
def test_windows_rejects_null_dacl_replay_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.historical.fs_security as fs_sec

    replay_root = tmp_path / "replays_null_dacl"
    create_private_dir(replay_root)
    current_sid = windows_current_user_sid()
    monkeypatch.setattr(
        fs_sec, "windows_inspect_path_security", lambda _path: (current_sid, None)
    )
    with pytest.raises(ReplayIsolationError, match="INSECURE_DIRECTORY_PERMISSIONS"):
        ReplayWorkspace.create_fresh(replay_root, _SPEC_ID, "run_01")


def test_rejects_hard_linked_db(tmp_path: Path) -> None:
    real_root = tmp_path / "real_root"
    create_private_dir(real_root)
    paths = ReplayWorkspace.create_fresh(
        real_root, _SPEC_ID, "run_02", manifest=_make_manifest("run_02")
    )
    paths.db_path.write_bytes(b"sqlite")
    extra_link = tmp_path / "hardlink.db"
    os.link(paths.db_path, extra_link)
    with pytest.raises(ReplayIsolationError, match="HARD_LINK_REJECTED"):
        ReplayWorkspace.revalidate(paths)


def test_rejects_symlink_replay_root_integration(tmp_path: Path) -> None:
    if not can_create_symlink(tmp_path):
        pytest.skip(
            "Current OS account lacks symlink creation privilege "
            "(e.g., Windows WinError 1314); covered by mocked metadata test "
            "test_rejects_reparse_point_or_symlink_metadata_mocked."
        )
    real_root = tmp_path / "real_root"
    create_private_dir(real_root)
    symlink_root = tmp_path / "symlink_root"
    symlink_root.symlink_to(real_root)
    with pytest.raises(ReplayIsolationError, match="SYMLINK_REJECTED"):
        ReplayWorkspace.create_fresh(symlink_root, _SPEC_ID, "run_01")


def test_rejects_reparse_point_or_symlink_metadata_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.replay.isolation as iso_mod

    target = tmp_path / "mocked_reparse_root"
    target.mkdir()

    # Mock lstat reporting either a POSIX symlink or a Windows reparse point.
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    fake_stat = SimpleNamespace(
        st_mode=stat.S_IFDIR | 0o700,
        st_file_attributes=reparse_flag,
    )
    monkeypatch.setattr(iso_mod, "is_reparse_or_symlink", lambda p: Path(p) == target)
    with pytest.raises(ReplayIsolationError, match="SYMLINK_REJECTED"):
        ReplayWorkspace.create_fresh(target, _SPEC_ID, "run_mock")

    # Also verify _check_dir_ownership_and_mode rejects a reparse stat result on Windows.
    monkeypatch.setattr(iso_mod.os, "lstat", lambda _p: fake_stat)
    if IS_WINDOWS:
        with pytest.raises(ReplayIsolationError, match="SYMLINK_REJECTED"):
            iso_mod._check_dir_ownership_and_mode(target)
    else:
        fake_posix_symlink = SimpleNamespace(
            st_mode=stat.S_IFLNK | 0o777,
            st_file_attributes=0,
        )
        monkeypatch.setattr(iso_mod.os, "lstat", lambda _p: fake_posix_symlink)
        with pytest.raises(ReplayIsolationError, match="SYMLINK_REJECTED"):
            iso_mod._check_dir_ownership_and_mode(target)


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
    # Replace run_dir with a fresh private directory at the same path (new inode/file index).
    moved = tmp_path / "moved_dir"
    paths.run_dir.rename(moved)
    create_private_dir(paths.run_dir)
    create_private_dir(paths.checkpoints_dir)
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
