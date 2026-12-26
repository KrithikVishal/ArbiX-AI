"""Unit tests for cross-platform filesystem security helpers (app.historical.fs_security)."""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.historical import fs_security
from app.historical.exceptions import DatasetIntegrityError
from app.historical.fs_security import (
    ACCESS_ALLOWED_ACE_TYPE,
    ACCESS_ALLOWED_CALLBACK_ACE_TYPE,
    ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE,
    ACCESS_ALLOWED_COMPOUND_ACE_TYPE,
    ACCESS_ALLOWED_OBJECT_ACE_TYPE,
    ACCESS_DENIED_ACE_TYPE,
    ACCESS_DENIED_CALLBACK_ACE_TYPE,
    ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE,
    ACCESS_DENIED_OBJECT_ACE_TYPE,
    IS_WINDOWS,
    can_create_symlink,
    classify_windows_ace,
    create_private_dir,
    is_reparse_or_symlink,
    windows_current_user_sid,
    windows_verify_owner_and_private_dacl,
)
from app.historical.store import HistoricalDatasetStore
from app.replay import ReplayIsolationError, ReplayWorkspace
from app.replay.checkpoint import CheckpointManager
from app.replay.exceptions import CheckpointIntegrityError

# Binary encoding of Everyone well-known SID: S-1-1-0 (12 bytes).
_EVERYONE_SID_BYTES = struct.pack("<BB6sI", 1, 1, b"\x00\x00\x00\x00\x00\x01", 0)


class _SecurityTestError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Finding 1: Windows ACE classification & parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ace_type,flags,expected_offset",
    [
        (ACCESS_ALLOWED_ACE_TYPE, 0, 8),
        (ACCESS_ALLOWED_CALLBACK_ACE_TYPE, 0, 8),
        (ACCESS_ALLOWED_OBJECT_ACE_TYPE, 0x00, 12),
        (ACCESS_ALLOWED_OBJECT_ACE_TYPE, 0x01, 28),
        (ACCESS_ALLOWED_OBJECT_ACE_TYPE, 0x02, 28),
        (ACCESS_ALLOWED_OBJECT_ACE_TYPE, 0x03, 44),
        (ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE, 0x00, 12),
        (ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE, 0x01, 28),
        (ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE, 0x02, 28),
        (ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE, 0x03, 44),
    ],
)
def test_classify_windows_ace_allow_types(
    ace_type: int, flags: int, expected_offset: int
) -> None:
    kind, offset = classify_windows_ace(ace_type, expected_offset + 12, object_flags=flags)
    assert kind == "allow"
    assert offset == expected_offset


@pytest.mark.parametrize(
    "ace_type",
    [
        ACCESS_DENIED_ACE_TYPE,
        ACCESS_DENIED_OBJECT_ACE_TYPE,
        ACCESS_DENIED_CALLBACK_ACE_TYPE,
        ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE,
    ],
)
def test_classify_windows_ace_deny_types(ace_type: int) -> None:
    kind, offset = classify_windows_ace(ace_type, 24)
    assert kind == "deny"
    assert offset is None


@pytest.mark.parametrize("bad_ace_type", [ACCESS_ALLOWED_COMPOUND_ACE_TYPE, 0x02, 0x03, 0x7F])
def test_classify_windows_ace_rejects_unsupported_types(bad_ace_type: int) -> None:
    with pytest.raises(ValueError, match="UNSUPPORTED_ACE_TYPE"):
        classify_windows_ace(bad_ace_type, 32)


@pytest.mark.parametrize(
    "ace_type",
    [ACCESS_ALLOWED_OBJECT_ACE_TYPE, ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE],
)
@pytest.mark.parametrize("bad_flags", [0x04, 0x08, 0x07])
def test_classify_windows_ace_rejects_unsupported_object_flags(
    ace_type: int, bad_flags: int
) -> None:
    with pytest.raises(ValueError, match="UNSUPPORTED_ACE_FLAGS"):
        classify_windows_ace(ace_type, 64, object_flags=bad_flags)


def test_classify_windows_ace_rejects_malformed_truncated_sizes() -> None:
    with pytest.raises(ValueError, match="MALFORMED_ACE"):
        classify_windows_ace(ACCESS_ALLOWED_ACE_TYPE, 3)
    with pytest.raises(ValueError, match="MALFORMED_ACE"):
        classify_windows_ace(ACCESS_ALLOWED_ACE_TYPE, 10)
    with pytest.raises(ValueError, match="MALFORMED_ACE"):
        classify_windows_ace(ACCESS_ALLOWED_OBJECT_ACE_TYPE, 20, object_flags=0x01)


@pytest.mark.skipif(not IS_WINDOWS, reason="Windows native ACE buffer inspection test.")
def test_windows_verify_dacl_parses_object_callback_and_rejects_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Construct real binary Windows ACE structures and drive windows_inspect_path_security."""
    target = tmp_path / "acl_target"
    create_private_dir(target)
    current_sid = windows_current_user_sid()

    def _run_with_aces(ace_buffers: list[bytes]) -> None:
        # Keep buffers alive for the duration of the mocked Win32 API calls.
        c_bufs = [ctypes.create_string_buffer(b, len(b)) for b in ace_buffers]

        def _fake_get_sec_info(
            _path, _obj_type, _sec_info, pp_owner, _pp_grp, pp_dacl, _pp_sacl, pp_sd
        ):
            # Populate a dummy owner pointer (unused because we mock _sid_to_string for owner),
            # a non-null dacl pointer, and a null sd pointer so LocalFree is a no-op.
            ctypes.cast(pp_owner, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0xDEAD)
            ctypes.cast(pp_dacl, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0xBEEF)
            ctypes.cast(pp_sd, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0)
            return 0

        def _fake_get_acl_info(_dacl, info_ptr, _info_len, _info_class):
            info = ctypes.cast(info_ptr, ctypes.POINTER(fs_security._ACL_SIZE_INFORMATION)).contents
            info.AceCount = len(c_bufs)
            info.AclBytesInUse = sum(len(b) for b in ace_buffers)
            info.AclBytesFree = 0
            return True

        def _fake_get_ace(_dacl, idx, pp_ace):
            addr = ctypes.addressof(c_bufs[idx])
            ctypes.cast(pp_ace, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(addr)
            return True

        orig_sid_to_str = fs_security._sid_to_string

        def _fake_sid_to_str(sid_ptr):
            if (sid_ptr.value if hasattr(sid_ptr, "value") else sid_ptr) == 0xDEAD:
                return current_sid
            return orig_sid_to_str(sid_ptr)

        monkeypatch.setattr(fs_security._advapi32, "GetNamedSecurityInfoW", _fake_get_sec_info)
        monkeypatch.setattr(fs_security._advapi32, "GetAclInformation", _fake_get_acl_info)
        monkeypatch.setattr(fs_security._advapi32, "GetAce", _fake_get_ace)
        monkeypatch.setattr(fs_security, "_sid_to_string", _fake_sid_to_str)
        monkeypatch.setattr(fs_security._kernel32, "LocalFree", lambda _p: 0)

        windows_verify_owner_and_private_dacl(
            target, is_dir=True, error_cls=_SecurityTestError
        )

    # 1. Object allow ACE granting FILE_WRITE_DATA (0x0002) to Everyone (S-1-1-0) -> REJECT.
    obj_flags = 0x01  # ACE_OBJECT_TYPE_PRESENT (16-byte GUID follows flags)
    obj_body = struct.pack("<II", 0x0002, obj_flags) + (b"\x11" * 16) + _EVERYONE_SID_BYTES
    obj_ace = struct.pack("<BBH", ACCESS_ALLOWED_OBJECT_ACE_TYPE, 0, 4 + len(obj_body)) + obj_body
    with pytest.raises(_SecurityTestError, match="INSECURE_DIRECTORY_PERMISSIONS.*S-1-1-0"):
        _run_with_aces([obj_ace])

    # 2. Callback allow ACE granting GENERIC_WRITE (0x40000000) to Everyone -> REJECT.
    cb_body = struct.pack("<I", 0x40000000) + _EVERYONE_SID_BYTES + b"\x00\x00\x00\x00"
    cb_ace = struct.pack("<BBH", ACCESS_ALLOWED_CALLBACK_ACE_TYPE, 0, 4 + len(cb_body)) + cb_body
    with pytest.raises(_SecurityTestError, match="INSECURE_DIRECTORY_PERMISSIONS.*S-1-1-0"):
        _run_with_aces([cb_ace])

    # 3. Callback object allow ACE granting FILE_WRITE_DATA (0x0002) to Everyone -> REJECT.
    cb_obj_body = (
        struct.pack("<II", 0x0002, 0x03) + (b"\x22" * 32) + _EVERYONE_SID_BYTES + b"\x00\x00"
    )
    cb_obj_ace = (
        struct.pack("<BBH", ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE, 0, 4 + len(cb_obj_body))
        + cb_obj_body
    )
    with pytest.raises(_SecurityTestError, match="INSECURE_DIRECTORY_PERMISSIONS.*S-1-1-0"):
        _run_with_aces([cb_obj_ace])

    # 4. Unsupported compound ACE (0x04) -> REJECT conservatively.
    comp_body = struct.pack("<IHH", 0x0001, 0, 0) + _EVERYONE_SID_BYTES
    comp_ace = (
        struct.pack("<BBH", ACCESS_ALLOWED_COMPOUND_ACE_TYPE, 0, 4 + len(comp_body)) + comp_body
    )
    with pytest.raises(_SecurityTestError, match="UNSUPPORTED_ACE_TYPE"):
        _run_with_aces([comp_ace])

    # 5. Deny ACE for Everyone alone does NOT grant access -> ACCEPT.
    deny_body = struct.pack("<I", 0x10000000) + _EVERYONE_SID_BYTES
    deny_ace = struct.pack("<BBH", ACCESS_DENIED_ACE_TYPE, 0, 4 + len(deny_body)) + deny_body
    _run_with_aces([deny_ace])

    # 6. Trusted SIDs (current user, SYSTEM S-1-5-18, Administrators S-1-5-32-544) with
    #    write/full-control allow ACEs -> ACCEPT via windows_inspect_path_security path.
    def _encode_sid_bytes(sid_str: str) -> bytes:
        parts = sid_str.split("-")
        assert parts[0] == "S"
        revision = int(parts[1])
        authority = int(parts[2])
        sub_auths = [int(p) for p in parts[3:]]
        return struct.pack(
            f"<BB6s{len(sub_auths)}I",
            revision,
            len(sub_auths),
            authority.to_bytes(6, byteorder="big"),
            *sub_auths,
        )

    trusted_aces = []
    for trusted_sid in (current_sid, "S-1-5-18", "S-1-5-32-544"):
        sid_bytes = _encode_sid_bytes(trusted_sid)
        body = struct.pack("<I", 0x1F01FF) + sid_bytes  # FILE_ALL_ACCESS
        trusted_aces.append(
            struct.pack("<BBH", ACCESS_ALLOWED_ACE_TYPE, 0, 4 + len(body)) + body
        )
    _run_with_aces(trusted_aces)


# ---------------------------------------------------------------------------
# Finding 2: is_reparse_or_symlink fails closed on unexpected OSError
# ---------------------------------------------------------------------------


def test_is_reparse_or_symlink_missing_and_normal_paths(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    assert is_reparse_or_symlink(missing) is False

    normal_file = tmp_path / "normal.txt"
    normal_file.write_text("ok", encoding="utf-8")
    assert is_reparse_or_symlink(normal_file) is False

    normal_dir = tmp_path / "normal_dir"
    normal_dir.mkdir()
    assert is_reparse_or_symlink(normal_dir) is False


def test_is_reparse_or_symlink_propagates_permission_and_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "unreadable"

    def _raise_perm(_path):
        raise PermissionError(errno.EACCES, "Access is denied")

    monkeypatch.setattr(fs_security.os, "lstat", _raise_perm)
    with pytest.raises(PermissionError):
        is_reparse_or_symlink(p)

    def _raise_oserr(_path):
        raise OSError(errno.EIO, "Sharing violation")

    monkeypatch.setattr(fs_security.os, "lstat", _raise_oserr)
    with pytest.raises(OSError, match="Sharing violation"):
        is_reparse_or_symlink(p)


def test_is_reparse_or_symlink_detects_symlink_and_reparse_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "link_or_reparse"
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

    monkeypatch.setattr(
        fs_security.os,
        "lstat",
        lambda _p: SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0),
    )
    assert is_reparse_or_symlink(p) is True

    if IS_WINDOWS:
        monkeypatch.setattr(
            fs_security.os,
            "lstat",
            lambda _p: SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o777, st_file_attributes=reparse_flag
            ),
        )
        assert is_reparse_or_symlink(p) is True


def test_callers_fail_closed_on_stat_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.historical.store as store_mod
    import app.replay.checkpoint as ckpt_mod
    import app.replay.isolation as iso_mod

    def _raise_perm(_path):
        raise PermissionError(errno.EACCES, "Access denied")

    monkeypatch.setattr(iso_mod, "is_reparse_or_symlink", _raise_perm)
    with pytest.raises(ReplayIsolationError, match="PATH_STAT_FAILED"):
        ReplayWorkspace.create_fresh(tmp_path / "r", "a" * 64, "run_01")

    monkeypatch.setattr(store_mod, "is_reparse_or_symlink", _raise_perm)
    with pytest.raises(DatasetIntegrityError, match="PATH_STAT_FAILED"):
        HistoricalDatasetStore(tmp_path / "s").dataset_path("ds1")

    ckpt_file = tmp_path / "ckpt_00000001.json"
    ckpt_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ckpt_mod, "is_reparse_or_symlink", _raise_perm)
    with pytest.raises(CheckpointIntegrityError, match="CHECKPOINT_STAT_FAILED"):
        CheckpointManager(tmp_path).load_and_verify(
            ckpt_file,
            expected_spec=None,  # type: ignore[arg-type]
            recovered_entry_seq=0,
            recovered_last_execution_id=None,
            recovered_execution_count=0,
            recovered_portfolio_state_digest="",
        )


# ---------------------------------------------------------------------------
# Finding 3: Safe symlink capability probe
# ---------------------------------------------------------------------------


def test_can_create_symlink_does_not_collide_or_delete_preexisting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_target = tmp_path / ".arbix_symlink_probe_target"
    legacy_link = tmp_path / ".arbix_symlink_probe_link"
    legacy_target.mkdir()
    legacy_link.write_text("do-not-delete", encoding="utf-8")

    # Simulate Windows WinError 1314 (no privilege).
    def _deny_symlink(_src, _dst, **_kw):
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(fs_security.os, "symlink", _deny_symlink)
    assert can_create_symlink(tmp_path) is False
    assert legacy_target.is_dir()
    assert legacy_link.read_text(encoding="utf-8") == "do-not-delete"
    # Probe must leave no extra temp dirs behind.
    assert {p.name for p in tmp_path.iterdir()} == {
        ".arbix_symlink_probe_target",
        ".arbix_symlink_probe_link",
    }

    # Simulate symlink success and verify probe cleans up ONLY its own link/target/root.
    def _fake_symlink(_src, dst, **_kw):
        Path(dst).write_text("probe", encoding="utf-8")

    monkeypatch.setattr(fs_security.os, "symlink", _fake_symlink)
    assert can_create_symlink(tmp_path) is True
    assert legacy_target.is_dir()
    assert legacy_link.read_text(encoding="utf-8") == "do-not-delete"
    assert {p.name for p in tmp_path.iterdir()} == {
        ".arbix_symlink_probe_target",
        ".arbix_symlink_probe_link",
    }
