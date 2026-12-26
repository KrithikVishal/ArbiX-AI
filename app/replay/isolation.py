"""Exclusive replay workspace and TOCTOU-hardened DB isolation (Milestone 10.2a).

Workspace layout:
    <replay_root>/<replay_spec_id>/<run_id>/
        run_manifest.json
        replay.db
        checkpoints/

Security precondition & residual TOCTOU limitation (architecture §9):
    Because ``DatabaseConnection.connect()`` (``app/database/connection.py``) calls
    ``sqlite3.connect(self._target)`` by filesystem path without ``O_NOFOLLOW``,
    pre-open path revalidation alone cannot completely eliminate TOCTOU races if an
    untrusted user or process has write permission to ``replay_root`` or ``<run_dir>``.

    Complete isolation therefore requires running replay inside a **private workspace
    owned by the current user (``uid == os.getuid()`` on POSIX; current user SID with
    a protected DACL restricted to current user, ``SYSTEM``, and ``Administrators`` on
    Windows) that untrusted users or processes cannot modify**.

    Windows-specific residual TOCTOU limitation:
        On Windows, ``SetNamedSecurityInfoW`` and ``GetNamedSecurityInfoW`` operate by
        path rather than an already-open directory handle, and ``os.O_NOFOLLOW`` is
        unavailable. A brief window exists between directory creation (``os.mkdir``)
        and applying the protected DACL. Running inside a private parent directory
        mitigates this window.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.historical.fs_security import (
    IS_WINDOWS,
    create_private_dir,
    is_reparse_or_symlink,
    is_stat_reparse_or_symlink,
    windows_verify_owner_and_private_dacl,
)
from app.historical.models import validate_dataset_id
from app.historical.validation import parse_strict_historical_json
from app.replay.config import REPLAY_WORKSPACE_KIND, RunManifest
from app.replay.exceptions import ReplayIsolationError

_SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")


class WorkspacePaths(BaseModel):
    """Validated filesystem paths and inode identity for an isolated replay run."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    replay_root: Path
    spec_dir: Path
    run_dir: Path
    manifest_path: Path
    db_path: Path
    checkpoints_dir: Path
    run_dir_dev: int
    run_dir_ino: int


def resolve_sqlite_url_path(database_url: str) -> Path | None:
    """Extract the local filesystem path from a SQLite URL, or ``None`` for ``:memory:``."""
    if not isinstance(database_url, str) or not database_url.startswith("sqlite:///"):
        return None
    raw_path = database_url[len("sqlite:///") :]
    if not raw_path or raw_path == ":memory:" or raw_path.startswith(":memory:?"):
        return None
    if "?" in raw_path:
        raw_path = raw_path.split("?", 1)[0]
    return Path(raw_path).resolve(strict=False)


def expand_protected_db_paths(db_paths: Sequence[str | Path]) -> tuple[Path, ...]:
    """Expand each protected SQLite DB path to include ``-wal``, ``-shm``, and ``-journal``."""
    expanded: list[Path] = []
    seen: set[Path] = set()
    for raw in db_paths:
        base = Path(raw)
        for suffix in ("", *_SQLITE_SIDECAR_SUFFIXES):
            candidate = Path(f"{base}{suffix}").resolve(strict=False)
            if candidate not in seen:
                seen.add(candidate)
                expanded.append(candidate)
    return tuple(expanded)


def _check_identifier(value: str, label: str) -> str:
    try:
        return validate_dataset_id(value)
    except ValueError as exc:
        raise ReplayIsolationError(f"INVALID_{label.upper()}: {exc}") from exc


def _check_dir_ownership_and_mode(path: Path) -> os.stat_result:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise ReplayIsolationError(
            f"DIRECTORY_STAT_FAILED: cannot stat '{path}' ({exc})."
        ) from exc
    if is_stat_reparse_or_symlink(st):
        raise ReplayIsolationError(
            f"SYMLINK_REJECTED: directory '{path}' cannot be a symlink or reparse point."
        )
    if not stat.S_ISDIR(st.st_mode):
        raise ReplayIsolationError(
            f"NOT_A_DIRECTORY: path '{path}' is not a directory."
        )
    if IS_WINDOWS:
        # Windows reports POSIX st_mode as 0o777 for normal directories; verify the
        # real NTFS owner SID and DACL instead of interpreting POSIX permission bits.
        windows_verify_owner_and_private_dacl(
            path, is_dir=True, error_cls=ReplayIsolationError
        )
    else:
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ReplayIsolationError(
                f"UNOWNED_DIRECTORY: '{path}' is owned by uid {st.st_uid}, "
                f"expected current uid {os.getuid()}."
            )
        if st.st_mode & 0o022 != 0:
            raise ReplayIsolationError(
                f"INSECURE_DIRECTORY_PERMISSIONS: '{path}' has mode "
                f"{oct(stat.S_IMODE(st.st_mode))}; group/world-writable directories are rejected."
            )
    return st


def _check_no_symlinks_to(base_dir: Path, target: Path) -> None:
    """Reject symlinks/reparse points on ``base_dir`` and every component up to ``target``."""
    if is_reparse_or_symlink(base_dir):
        raise ReplayIsolationError(
            f"SYMLINK_REJECTED: root directory '{base_dir}' cannot be a symlink or reparse point."
        )
    try:
        rel = target.relative_to(base_dir)
    except ValueError as exc:
        raise ReplayIsolationError(
            f"PATH_TRAVERSAL_REJECTED: '{target}' escapes '{base_dir}'."
        ) from exc

    current = base_dir
    for part in rel.parts:
        current = current / part
        if is_reparse_or_symlink(current):
            raise ReplayIsolationError(
                f"SYMLINK_REJECTED: path component '{current}' cannot be a symlink or reparse point."
            )


def _check_containment(base_dir: Path, candidate: Path) -> None:
    resolved_base = base_dir.resolve(strict=False)
    resolved_target = candidate.resolve(strict=False)
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise ReplayIsolationError(
            f"PATH_TRAVERSAL_REJECTED: '{candidate}' escapes root '{resolved_base}'."
        ) from exc


def _check_file_safety(path: Path, protected_paths: Sequence[Path]) -> None:
    if is_reparse_or_symlink(path):
        raise ReplayIsolationError(
            f"SYMLINK_REJECTED: target file '{path}' cannot be a symlink or reparse point."
        )
    if not path.exists():
        resolved = path.resolve(strict=False)
        for protected in protected_paths:
            if resolved == protected.resolve(strict=False):
                raise ReplayIsolationError(
                    f"PROTECTED_PATH_COLLISION: '{path}' matches protected path '{protected}'."
                )
        return

    st = os.lstat(path)
    if st.st_nlink > 1:
        raise ReplayIsolationError(
            f"HARD_LINK_REJECTED: target file '{path}' has link count {st.st_nlink} (> 1)."
        )
    if IS_WINDOWS:
        windows_verify_owner_and_private_dacl(
            path, is_dir=False, error_cls=ReplayIsolationError
        )
    elif hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise ReplayIsolationError(
            f"UNOWNED_FILE: '{path}' is owned by uid {st.st_uid}, expected {os.getuid()}."
        )
    for protected in protected_paths:
        if protected.exists():
            try:
                if os.path.samefile(path, protected):
                    raise ReplayIsolationError(
                        f"PROTECTED_PATH_COLLISION: '{path}' refers to the same file as "
                        f"protected path '{protected}'."
                    )
            except OSError:
                pass
        if path.resolve(strict=False) == protected.resolve(strict=False):
            raise ReplayIsolationError(
                f"PROTECTED_PATH_COLLISION: '{path}' matches protected path '{protected}'."
            )


def _check_no_historical_overlap(run_dir: Path, historical_root: Path | None) -> None:
    if historical_root is None:
        return
    resolved_run = run_dir.resolve(strict=False)
    resolved_hist = historical_root.resolve(strict=False)
    if resolved_run == resolved_hist:
        raise ReplayIsolationError(
            f"HISTORICAL_ROOT_COLLISION: replay directory '{run_dir}' equals historical root."
        )
    try:
        resolved_run.relative_to(resolved_hist)
        raise ReplayIsolationError(
            f"HISTORICAL_ROOT_COLLISION: replay directory '{run_dir}' cannot reside inside "
            f"historical dataset root '{historical_root}'."
        )
    except ValueError:
        pass
    try:
        resolved_hist.relative_to(resolved_run)
        raise ReplayIsolationError(
            f"HISTORICAL_ROOT_COLLISION: historical root '{historical_root}' cannot reside "
            f"inside replay directory '{run_dir}'."
        )
    except ValueError:
        pass


def _write_manifest_exclusive(manifest_path: Path, manifest: RunManifest) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    payload = (
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    try:
        fd = os.open(str(manifest_path), flags, 0o600)
    except FileExistsError as exc:
        raise ReplayIsolationError(
            f"MANIFEST_ALREADY_EXISTS: '{manifest_path}' already exists."
        ) from exc
    except OSError as exc:
        raise ReplayIsolationError(
            f"MANIFEST_WRITE_FAILED: cannot create '{manifest_path}' ({exc})."
        ) from exc
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        if manifest_path.exists():
            try:
                manifest_path.unlink()
            except OSError:
                pass
        raise


def _read_manifest_nofollow(manifest_path: Path) -> RunManifest:
    if is_reparse_or_symlink(manifest_path):
        raise ReplayIsolationError(
            f"SYMLINK_REJECTED: manifest '{manifest_path}' cannot be a symlink or reparse point."
        )
    if not manifest_path.exists():
        raise ReplayIsolationError(
            f"UNOWNED_WORKSPACE: missing required ownership manifest at '{manifest_path}'."
        )
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(str(manifest_path), flags)
    except OSError as exc:
        raise ReplayIsolationError(
            f"MANIFEST_OPEN_FAILED: cannot safely open '{manifest_path}' ({exc})."
        ) from exc
    try:
        st = os.fstat(fd)
        if st.st_nlink > 1:
            raise ReplayIsolationError(
                f"HARD_LINK_REJECTED: manifest '{manifest_path}' has link count {st.st_nlink}."
            )
        if IS_WINDOWS:
            windows_verify_owner_and_private_dacl(
                manifest_path, is_dir=False, error_cls=ReplayIsolationError
            )
        elif hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ReplayIsolationError(
                f"UNOWNED_FILE: manifest '{manifest_path}' is owned by uid {st.st_uid}."
            )
        with os.fdopen(fd, "rb") as fh:
            raw_text = fh.read().decode("utf-8")
    except ReplayIsolationError:
        raise
    except Exception as exc:
        raise ReplayIsolationError(
            f"MANIFEST_READ_FAILED: failed reading '{manifest_path}' ({exc})."
        ) from exc

    try:
        parsed = parse_strict_historical_json(raw_text)
        manifest = RunManifest.model_validate(parsed)
    except Exception as exc:
        raise ReplayIsolationError(
            f"MANIFEST_INVALID: ownership manifest at '{manifest_path}' is invalid ({exc})."
        ) from exc
    if manifest.workspace_kind != REPLAY_WORKSPACE_KIND:
        raise ReplayIsolationError(
            f"UNOWNED_WORKSPACE: unexpected workspace_kind '{manifest.workspace_kind}'."
        )
    return manifest


class ReplayWorkspace:
    """Manages exclusive, isolated, TOCTOU-hardened replay run directories.

    Security precondition:
        ``DatabaseConnection.connect()`` opens SQLite by path without ``O_NOFOLLOW``.
        Always run inside a private directory owned by the current user that untrusted
        users/processes cannot modify.
    """

    @staticmethod
    def create_fresh(
        replay_root: str | Path,
        replay_spec_id: str,
        run_id: str,
        *,
        protected_db_paths: Sequence[str | Path] = (),
        historical_root: str | Path | None = None,
        manifest: RunManifest | None = None,
    ) -> WorkspacePaths:
        """Create an exclusive private replay run workspace and verify isolation."""
        clean_spec_id = _check_identifier(replay_spec_id, "replay_spec_id")
        clean_run_id = _check_identifier(run_id, "run_id")

        root = Path(replay_root)
        if is_reparse_or_symlink(root):
            raise ReplayIsolationError(
                f"SYMLINK_REJECTED: replay_root '{root}' cannot be a symlink or reparse point."
            )

        spec_dir = root / clean_spec_id
        run_dir = spec_dir / clean_run_id
        expanded_protected = expand_protected_db_paths(protected_db_paths)
        hist_path = Path(historical_root) if historical_root is not None else None
        # Validate historical overlap BEFORE creating any directories under replay_root.
        _check_no_historical_overlap(run_dir, hist_path)

        if not root.exists():
            create_private_dir(root, parents=True, exist_ok=True)
        _check_dir_ownership_and_mode(root)

        _check_no_symlinks_to(root, spec_dir)
        _check_containment(root, spec_dir)
        if not spec_dir.exists():
            create_private_dir(spec_dir)
        _check_dir_ownership_and_mode(spec_dir)

        _check_no_symlinks_to(root, run_dir)
        _check_containment(root, run_dir)

        try:
            create_private_dir(run_dir)
        except FileExistsError as exc:
            raise ReplayIsolationError(
                f"RUN_DIRECTORY_EXISTS: replay run directory '{run_dir}' already exists."
            ) from exc

        run_stat = _check_dir_ownership_and_mode(run_dir)
        checkpoints_dir = run_dir / "checkpoints"
        create_private_dir(checkpoints_dir)

        manifest_path = run_dir / "run_manifest.json"
        db_path = run_dir / "replay.db"
        _check_file_safety(manifest_path, expanded_protected)
        _check_file_safety(db_path, expanded_protected)

        if manifest is not None:
            if manifest.replay_spec_id != clean_spec_id or manifest.run_id != clean_run_id:
                raise ReplayIsolationError(
                    "MANIFEST_ID_MISMATCH: RunManifest identifiers do not match workspace path."
                )
            _write_manifest_exclusive(manifest_path, manifest)

        return WorkspacePaths(
            replay_root=root,
            spec_dir=spec_dir,
            run_dir=run_dir,
            manifest_path=manifest_path,
            db_path=db_path,
            checkpoints_dir=checkpoints_dir,
            run_dir_dev=run_stat.st_dev,
            run_dir_ino=run_stat.st_ino,
        )

    @staticmethod
    def revalidate(
        paths: WorkspacePaths,
        *,
        protected_db_paths: Sequence[str | Path] = (),
        historical_root: str | Path | None = None,
    ) -> None:
        """Re-verify directory inode, symlink absence, permissions, and containment.

        Call immediately before instantiating ``DatabaseConnection(paths.db_path)``.
        """
        _check_dir_ownership_and_mode(paths.replay_root)
        _check_no_symlinks_to(paths.replay_root, paths.db_path)
        _check_no_symlinks_to(paths.replay_root, paths.manifest_path)
        _check_no_symlinks_to(paths.replay_root, paths.checkpoints_dir)
        _check_containment(paths.replay_root, paths.db_path)
        _check_containment(paths.replay_root, paths.manifest_path)
        _check_containment(paths.replay_root, paths.checkpoints_dir)

        _check_dir_ownership_and_mode(paths.spec_dir)
        run_stat = _check_dir_ownership_and_mode(paths.run_dir)
        if run_stat.st_dev != paths.run_dir_dev or run_stat.st_ino != paths.run_dir_ino:
            raise ReplayIsolationError(
                f"DIRECTORY_IDENTITY_CHANGED: '{paths.run_dir}' inode changed from "
                f"({paths.run_dir_dev}, {paths.run_dir_ino}) to "
                f"({run_stat.st_dev}, {run_stat.st_ino})."
            )
        _check_dir_ownership_and_mode(paths.checkpoints_dir)

        hist_path = Path(historical_root) if historical_root is not None else None
        _check_no_historical_overlap(paths.run_dir, hist_path)

        expanded_protected = expand_protected_db_paths(protected_db_paths)
        _check_file_safety(paths.manifest_path, expanded_protected)
        _check_file_safety(paths.db_path, expanded_protected)
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _check_file_safety(Path(f"{paths.db_path}{suffix}"), expanded_protected)

    @staticmethod
    def open_for_resume(
        replay_root: str | Path,
        replay_spec_id: str,
        run_id: str,
        *,
        protected_db_paths: Sequence[str | Path] = (),
        historical_root: str | Path | None = None,
    ) -> tuple[WorkspacePaths, RunManifest]:
        """Validate an existing owned replay workspace and return its paths and manifest."""
        clean_spec_id = _check_identifier(replay_spec_id, "replay_spec_id")
        clean_run_id = _check_identifier(run_id, "run_id")

        root = Path(replay_root)
        _check_dir_ownership_and_mode(root)

        spec_dir = root / clean_spec_id
        run_dir = spec_dir / clean_run_id
        manifest_path = run_dir / "run_manifest.json"
        db_path = run_dir / "replay.db"
        checkpoints_dir = run_dir / "checkpoints"

        _check_no_symlinks_to(root, db_path)
        _check_no_symlinks_to(root, manifest_path)
        _check_no_symlinks_to(root, checkpoints_dir)
        _check_containment(root, run_dir)
        _check_dir_ownership_and_mode(spec_dir)
        run_stat = _check_dir_ownership_and_mode(run_dir)
        _check_dir_ownership_and_mode(checkpoints_dir)

        hist_path = Path(historical_root) if historical_root is not None else None
        _check_no_historical_overlap(run_dir, hist_path)

        expanded_protected = expand_protected_db_paths(protected_db_paths)
        _check_file_safety(manifest_path, expanded_protected)
        _check_file_safety(db_path, expanded_protected)
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _check_file_safety(Path(f"{db_path}{suffix}"), expanded_protected)

        manifest = _read_manifest_nofollow(manifest_path)
        if manifest.replay_spec_id != clean_spec_id or manifest.run_id != clean_run_id:
            raise ReplayIsolationError(
                f"MANIFEST_ID_MISMATCH: manifest identifies "
                f"({manifest.replay_spec_id}, {manifest.run_id}), expected "
                f"({clean_spec_id}, {clean_run_id})."
            )

        paths = WorkspacePaths(
            replay_root=root,
            spec_dir=spec_dir,
            run_dir=run_dir,
            manifest_path=manifest_path,
            db_path=db_path,
            checkpoints_dir=checkpoints_dir,
            run_dir_dev=run_stat.st_dev,
            run_dir_ino=run_stat.st_ino,
        )
        return paths, manifest


__all__ = [
    "ReplayWorkspace",
    "WorkspacePaths",
    "expand_protected_db_paths",
    "resolve_sqlite_url_path",
]
