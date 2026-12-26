"""Cross-platform filesystem security helpers for POSIX and native Windows.

POSIX guarantees:
- Ownership checked via ``st_uid == os.getuid()``.
- Group/world-writable directories rejected via ``st_mode & 0o022 != 0``.
- Symlinks rejected via ``stat.S_ISLNK`` / ``Path.is_symlink()``.
- Hard links rejected via ``st_nlink > 1``.
- Directories created/tightened with mode ``0o700``.

Windows guarantees (zero-dependency via ``ctypes`` + ``advapi32.dll`` / ``kernel32.dll``):
- POSIX ``st_mode`` bits (which Python reports as ``0o777`` for normal directories on
  Windows) are NEVER interpreted as Windows ACL permissions.
- Symlinks, NTFS junctions, and other reparse points are rejected via
  ``FILE_ATTRIBUTE_REPARSE_POINT`` as well as ``stat.S_ISLNK``.
- Directory and file ownership is verified against the current process token user SID
  using ``OpenProcessToken`` / ``GetTokenInformation`` / ``GetNamedSecurityInfoW``.
- Directory DACLs are verified to reject NULL DACLs and any ``ACCESS_ALLOWED_ACE``
  granting write/modify/delete/ownership rights to any SID other than the current user,
  ``NT AUTHORITY\\SYSTEM`` (``S-1-5-18``), or ``BUILTIN\\Administrators``
  (``S-1-5-32-544``).
- Newly created private directories receive a protected DACL (``D:P``) blocking
  inheritance of permissive parent ACEs (such as ``%TEMP%``), granting full control
  only to the current user, ``SYSTEM``, and ``Administrators``.
- Hard links are rejected via NTFS ``st_nlink > 1``.

Residual TOCTOU limitations:
- On both POSIX and Windows, SQLite opens databases by filesystem path
  (``sqlite3.connect(path)`` without ``O_NOFOLLOW`` / handle-based open), so pre-open
  checks cannot fully prevent races against another process that already has write
  access to the workspace directory.
- On Windows, ``SetNamedSecurityInfoW`` and ``GetNamedSecurityInfoW`` operate by path
  rather than by an already-open directory handle, and a brief window exists between
  directory creation (``os.mkdir``) and applying the protected DACL via
  ``SetNamedSecurityInfoW``. Running inside a private parent directory mitigates this
  window.
"""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

IS_WINDOWS: bool = os.name == "nt"

# Standard Windows well-known SIDs allowed to hold write access on private workspaces.
_SYSTEM_SID = "S-1-5-18"
_ADMINISTRATORS_SID = "S-1-5-32-544"

# File attribute flag for symlinks, junctions, and mount points on Windows.
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

# Windows ACE type constants (winnt.h).
ACCESS_ALLOWED_ACE_TYPE = 0x00
ACCESS_DENIED_ACE_TYPE = 0x01
ACCESS_ALLOWED_COMPOUND_ACE_TYPE = 0x04
ACCESS_ALLOWED_OBJECT_ACE_TYPE = 0x05
ACCESS_DENIED_OBJECT_ACE_TYPE = 0x06
ACCESS_ALLOWED_CALLBACK_ACE_TYPE = 0x09
ACCESS_DENIED_CALLBACK_ACE_TYPE = 0x0A
ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE = 0x0B
ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE = 0x0C

_ACE_OBJECT_TYPE_PRESENT = 0x01
_ACE_INHERITED_OBJECT_TYPE_PRESENT = 0x02
_GUID_SIZE = 16
_MIN_SID_SIZE = 8  # Revision(1) + SubAuthorityCount(1) + IdentifierAuthority(6)

_DENY_ACE_TYPES = frozenset(
    {
        ACCESS_DENIED_ACE_TYPE,
        ACCESS_DENIED_OBJECT_ACE_TYPE,
        ACCESS_DENIED_CALLBACK_ACE_TYPE,
        ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE,
    }
)


def classify_windows_ace(
    ace_type: int,
    ace_size: int,
    *,
    object_flags: int = 0,
) -> tuple[str, int | None]:
    """Classify a Windows DACL ACE type and compute its SID offset for allow ACEs.

    Returns:
        ``("allow", sid_offset)`` for supported access-granting ACE types:
        - ``ACCESS_ALLOWED_ACE_TYPE`` (0x00)
        - ``ACCESS_ALLOWED_OBJECT_ACE_TYPE`` (0x05)
        - ``ACCESS_ALLOWED_CALLBACK_ACE_TYPE`` (0x09)
        - ``ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE`` (0x0B)
        ``("deny", None)`` for known deny ACE types (0x01, 0x06, 0x0A, 0x0C).

    Raises:
        ValueError: For unsupported/compound/unknown ACE types or malformed/truncated
            ACE sizes so inspection always fails closed.
    """
    if ace_size < 4:
        raise ValueError(f"MALFORMED_ACE: ACE size {ace_size} is smaller than ACE_HEADER (4 bytes).")

    if ace_type in _DENY_ACE_TYPES:
        return "deny", None

    if ace_type in (ACCESS_ALLOWED_ACE_TYPE, ACCESS_ALLOWED_CALLBACK_ACE_TYPE):
        sid_offset = 8  # ACE_HEADER(4) + Mask(4)
        if ace_size < sid_offset + _MIN_SID_SIZE:
            raise ValueError(
                f"MALFORMED_ACE: allow ACE type 0x{ace_type:02x} has truncated size "
                f"{ace_size} (need >= {sid_offset + _MIN_SID_SIZE})."
            )
        return "allow", sid_offset

    if ace_type in (ACCESS_ALLOWED_OBJECT_ACE_TYPE, ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE):
        # ACE_HEADER(4) + Mask(4) + Flags(4) + optional ObjectType GUID + optional InheritedObjectType GUID
        if ace_size < 12:
            raise ValueError(
                f"MALFORMED_ACE: object allow ACE type 0x{ace_type:02x} has truncated size "
                f"{ace_size} (need >= 12)."
            )
        supported_flags = _ACE_OBJECT_TYPE_PRESENT | _ACE_INHERITED_OBJECT_TYPE_PRESENT
        if object_flags & ~supported_flags:
            raise ValueError(
                f"UNSUPPORTED_ACE_FLAGS: object allow ACE type 0x{ace_type:02x} has "
                f"unsupported flags 0x{object_flags:x}; failing closed."
            )
        sid_offset = 12
        if object_flags & _ACE_OBJECT_TYPE_PRESENT:
            sid_offset += _GUID_SIZE
        if object_flags & _ACE_INHERITED_OBJECT_TYPE_PRESENT:
            sid_offset += _GUID_SIZE
        if ace_size < sid_offset + _MIN_SID_SIZE:
            raise ValueError(
                f"MALFORMED_ACE: object allow ACE type 0x{ace_type:02x} has truncated size "
                f"{ace_size} (need >= {sid_offset + _MIN_SID_SIZE} for flags 0x{object_flags:x})."
            )
        return "allow", sid_offset

    raise ValueError(
        f"UNSUPPORTED_ACE_TYPE: Windows DACL contains unsupported ACE type 0x{ace_type:02x}; "
        "failing closed."
    )


def is_stat_reparse_or_symlink(st: os.stat_result) -> bool:
    """Return True if ``st`` represents a symlink or (on Windows) any reparse point."""
    if stat.S_ISLNK(st.st_mode):
        return True
    if IS_WINDOWS:
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
    return False


def is_reparse_or_symlink(path: Path) -> bool:
    """Return True if ``path`` exists as a symlink or (on Windows) any reparse point.

    Returns ``False`` ONLY when ``path`` does not exist (``FileNotFoundError``).
    Unexpected errors such as ``PermissionError``, access denied, or sharing
    violations are propagated so callers never fail open.
    """
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    return is_stat_reparse_or_symlink(st)


def can_create_symlink(target_dir: Path) -> bool:
    """Safely probe whether the current process can create a symlink in ``target_dir``.

    Creates an isolated temporary directory via ``tempfile.mkdtemp`` so the probe
    never collides with or deletes pre-existing files or directories.
    """
    probe_root: Path | None = None
    probe_target: Path | None = None
    probe_link: Path | None = None
    target_created = False
    link_created = False
    try:
        probe_root = Path(tempfile.mkdtemp(dir=str(target_dir), prefix=".arbix_symlink_probe_"))
        probe_target = probe_root / "target"
        probe_link = probe_root / "link"
        probe_target.mkdir()
        target_created = True
        os.symlink(probe_target, probe_link, target_is_directory=True)
        link_created = True
        return True
    except OSError:
        return False
    finally:
        if link_created and probe_link is not None:
            try:
                probe_link.unlink()
            except OSError:
                pass
        if target_created and probe_target is not None:
            try:
                probe_target.rmdir()
            except OSError:
                pass
        if probe_root is not None:
            try:
                probe_root.rmdir()
            except OSError:
                pass


if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _TOKEN_QUERY = 0x0008
    _TOKEN_USER_CLASS = 1
    _SE_FILE_OBJECT = 1
    _OWNER_SECURITY_INFORMATION = 0x00000001
    _DACL_SECURITY_INFORMATION = 0x00000004
    _PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
    _SDDL_REVISION_1 = 1
    _ACL_SIZE_INFORMATION_CLASS = 2
    _ACCESS_ALLOWED_ACE_TYPE = 0

    # Access mask bits that grant write, modify, delete, or ACL/owner mutation rights.
    _FILE_WRITE_DATA = 0x0002
    _FILE_APPEND_DATA = 0x0004
    _FILE_WRITE_EA = 0x0010
    _FILE_DELETE_CHILD = 0x0040
    _FILE_WRITE_ATTRIBUTES = 0x0100
    _DELETE = 0x00010000
    _WRITE_DAC = 0x00040000
    _WRITE_OWNER = 0x00080000
    _GENERIC_WRITE = 0x40000000
    _GENERIC_ALL = 0x10000000
    _WINDOWS_WRITE_RIGHTS = (
        _FILE_WRITE_DATA
        | _FILE_APPEND_DATA
        | _FILE_WRITE_EA
        | _FILE_DELETE_CHILD
        | _FILE_WRITE_ATTRIBUTES
        | _DELETE
        | _WRITE_DAC
        | _WRITE_OWNER
        | _GENERIC_WRITE
        | _GENERIC_ALL
    )

    class _SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("Sid", ctypes.c_void_p),
            ("Attributes", wintypes.DWORD),
        ]

    class _TOKEN_USER(ctypes.Structure):
        _fields_ = [("User", _SID_AND_ATTRIBUTES)]

    class _ACL_SIZE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("AceCount", wintypes.DWORD),
            ("AclBytesInUse", wintypes.DWORD),
            ("AclBytesFree", wintypes.DWORD),
        ]

    class _ACE_HEADER(ctypes.Structure):
        _fields_ = [
            ("AceType", ctypes.c_ubyte),
            ("AceFlags", ctypes.c_ubyte),
            ("AceSize", wintypes.WORD),
        ]

    class _ACCESS_ALLOWED_ACE(ctypes.Structure):
        _fields_ = [
            ("Header", _ACE_HEADER),
            ("Mask", wintypes.DWORD),
            ("SidStart", wintypes.DWORD),
        ]

    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.GetCurrentProcess.argtypes = []

    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    _kernel32.LocalFree.restype = wintypes.HLOCAL
    _kernel32.LocalFree.argtypes = [wintypes.HLOCAL]

    _advapi32.OpenProcessToken.restype = wintypes.BOOL
    _advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]

    _advapi32.GetTokenInformation.restype = wintypes.BOOL
    _advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]

    _advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    _advapi32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.LPWSTR),
    ]

    _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
    _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.ULONG),
    ]

    _advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    _advapi32.GetSecurityDescriptorDacl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.BOOL),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.BOOL),
    ]

    _advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    _advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]

    _advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    _advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]

    _advapi32.GetAclInformation.restype = wintypes.BOOL
    _advapi32.GetAclInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_int,
    ]

    _advapi32.GetAce.restype = wintypes.BOOL
    _advapi32.GetAce.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
    ]

    def _sid_to_string(sid_ptr: ctypes.c_void_p) -> str:
        str_ptr = wintypes.LPWSTR()
        if not _advapi32.ConvertSidToStringSidW(sid_ptr, ctypes.byref(str_ptr)):
            err = ctypes.get_last_error()
            raise OSError(err, f"ConvertSidToStringSidW failed: {ctypes.FormatError(err)}")
        try:
            value = str_ptr.value
            if not value:
                raise OSError("ConvertSidToStringSidW returned empty SID string.")
            return value
        finally:
            _kernel32.LocalFree(ctypes.cast(str_ptr, wintypes.HLOCAL))

    def windows_current_user_sid() -> str:
        """Return the string SID of the current Windows process user."""
        token = wintypes.HANDLE()
        if not _advapi32.OpenProcessToken(
            _kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)
        ):
            err = ctypes.get_last_error()
            raise OSError(err, f"OpenProcessToken failed: {ctypes.FormatError(err)}")
        try:
            needed = wintypes.DWORD(0)
            _advapi32.GetTokenInformation(
                token, _TOKEN_USER_CLASS, None, 0, ctypes.byref(needed)
            )
            if needed.value == 0:
                err = ctypes.get_last_error()
                raise OSError(err, f"GetTokenInformation size query failed: {ctypes.FormatError(err)}")
            buf = ctypes.create_string_buffer(needed.value)
            if not _advapi32.GetTokenInformation(
                token, _TOKEN_USER_CLASS, buf, needed.value, ctypes.byref(needed)
            ):
                err = ctypes.get_last_error()
                raise OSError(err, f"GetTokenInformation failed: {ctypes.FormatError(err)}")
            token_user = ctypes.cast(buf, ctypes.POINTER(_TOKEN_USER)).contents
            return _sid_to_string(token_user.User.Sid)
        finally:
            _kernel32.CloseHandle(token)

    def windows_set_private_dir_dacl(path: Path) -> None:
        """Apply a protected DACL restricting ``path`` to current user, SYSTEM, and Admins."""
        user_sid = windows_current_user_sid()
        sddl = f"D:P(A;OICI;FA;;;{user_sid})(A;OICI;FA;;;{_SYSTEM_SID})(A;OICI;FA;;;{_ADMINISTRATORS_SID})"
        sd_ptr = ctypes.c_void_p()
        if not _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, _SDDL_REVISION_1, ctypes.byref(sd_ptr), None
        ):
            err = ctypes.get_last_error()
            raise OSError(
                err,
                f"ConvertStringSecurityDescriptorToSecurityDescriptorW failed: {ctypes.FormatError(err)}",
            )
        try:
            dacl_present = wintypes.BOOL(False)
            dacl_defaulted = wintypes.BOOL(False)
            dacl_ptr = ctypes.c_void_p()
            if not _advapi32.GetSecurityDescriptorDacl(
                sd_ptr,
                ctypes.byref(dacl_present),
                ctypes.byref(dacl_ptr),
                ctypes.byref(dacl_defaulted),
            ):
                err = ctypes.get_last_error()
                raise OSError(err, f"GetSecurityDescriptorDacl failed: {ctypes.FormatError(err)}")
            if not dacl_present.value or not dacl_ptr.value:
                raise OSError("Private DACL SDDL did not produce a valid DACL.")

            status = _advapi32.SetNamedSecurityInfoW(
                str(path),
                _SE_FILE_OBJECT,
                _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION,
                None,
                None,
                dacl_ptr,
                None,
            )
            if status != 0:
                raise OSError(status, f"SetNamedSecurityInfoW failed: {ctypes.FormatError(status)}")
        finally:
            _kernel32.LocalFree(sd_ptr)

    def windows_inspect_path_security(path: Path) -> tuple[str, list[tuple[str, int]] | None]:
        """Return ``(owner_sid, allowed_aces)`` for ``path``.

        ``allowed_aces`` is a list of ``(sid_str, access_mask)`` tuples for every
        ``ACCESS_ALLOWED_ACE`` in the DACL, or ``None`` if the object has a NULL DACL
        (which grants unrestricted full access to everyone).
        """
        owner_sid_ptr = ctypes.c_void_p()
        dacl_ptr = ctypes.c_void_p()
        sd_ptr = ctypes.c_void_p()
        status = _advapi32.GetNamedSecurityInfoW(
            str(path),
            _SE_FILE_OBJECT,
            _OWNER_SECURITY_INFORMATION | _DACL_SECURITY_INFORMATION,
            ctypes.byref(owner_sid_ptr),
            None,
            ctypes.byref(dacl_ptr),
            None,
            ctypes.byref(sd_ptr),
        )
        if status != 0:
            raise OSError(status, f"GetNamedSecurityInfoW failed: {ctypes.FormatError(status)}")
        try:
            owner_sid = _sid_to_string(owner_sid_ptr)
            if not dacl_ptr.value:
                return owner_sid, None

            acl_info = _ACL_SIZE_INFORMATION()
            if not _advapi32.GetAclInformation(
                dacl_ptr,
                ctypes.byref(acl_info),
                ctypes.sizeof(acl_info),
                _ACL_SIZE_INFORMATION_CLASS,
            ):
                err = ctypes.get_last_error()
                raise OSError(err, f"GetAclInformation failed: {ctypes.FormatError(err)}")

            allowed_aces: list[tuple[str, int]] = []
            for idx in range(acl_info.AceCount):
                ace_ptr = ctypes.c_void_p()
                if not _advapi32.GetAce(dacl_ptr, idx, ctypes.byref(ace_ptr)):
                    err = ctypes.get_last_error()
                    raise OSError(err, f"GetAce failed at index {idx}: {ctypes.FormatError(err)}")
                header = ctypes.cast(ace_ptr, ctypes.POINTER(_ACE_HEADER)).contents
                ace_type = int(header.AceType)
                ace_size = int(header.AceSize)
                object_flags = 0
                if ace_type in (
                    ACCESS_ALLOWED_OBJECT_ACE_TYPE,
                    ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE,
                ):
                    if ace_size < 12:
                        raise ValueError(
                            f"MALFORMED_ACE: object allow ACE type 0x{ace_type:02x} at index "
                            f"{idx} has truncated size {ace_size} (need >= 12)."
                        )
                    object_flags = int(
                        wintypes.DWORD.from_address(ace_ptr.value + 8).value  # type: ignore[operator]
                    )

                kind, sid_offset = classify_windows_ace(
                    ace_type, ace_size, object_flags=object_flags
                )
                if kind == "deny":
                    continue
                assert sid_offset is not None
                mask = int(wintypes.DWORD.from_address(ace_ptr.value + 4).value)  # type: ignore[operator]
                sid_ptr = ctypes.c_void_p(ace_ptr.value + sid_offset)  # type: ignore[operator]
                allowed_aces.append((_sid_to_string(sid_ptr), mask))
            return owner_sid, allowed_aces
        finally:
            _kernel32.LocalFree(sd_ptr)

    def windows_verify_owner_and_private_dacl(
        path: Path,
        *,
        is_dir: bool,
        error_cls: type[Exception],
    ) -> None:
        """Verify Windows owner SID and (for directories) reject untrusted write ACEs."""
        try:
            current_sid = windows_current_user_sid()
            owner_sid, allowed_aces = windows_inspect_path_security(path)
        except ValueError as exc:
            raise error_cls(
                f"INSECURE_DIRECTORY_PERMISSIONS: {exc} (path='{path}')"
            ) from exc
        except OSError as exc:
            raise error_cls(
                f"WINDOWS_SECURITY_CHECK_FAILED: cannot inspect security descriptor for "
                f"'{path}' ({exc})."
            ) from exc

        if owner_sid != current_sid:
            label = "UNOWNED_DIRECTORY" if is_dir else "UNOWNED_FILE"
            raise error_cls(
                f"{label}: '{path}' is owned by Windows SID '{owner_sid}', "
                f"expected current user SID '{current_sid}'."
            )

        if not is_dir:
            return

        if allowed_aces is None:
            raise error_cls(
                f"INSECURE_DIRECTORY_PERMISSIONS: Windows NULL DACL on '{path}' grants "
                "unrestricted access to all users."
            )

        trusted_sids = {current_sid, _SYSTEM_SID, _ADMINISTRATORS_SID}
        for sid_str, mask in allowed_aces:
            if sid_str not in trusted_sids and (mask & _WINDOWS_WRITE_RIGHTS) != 0:
                raise error_cls(
                    f"INSECURE_DIRECTORY_PERMISSIONS: Windows DACL on '{path}' grants "
                    f"write access ({mask:#x}) to untrusted SID '{sid_str}'."
                )

else:

    def windows_current_user_sid() -> str:
        raise NotImplementedError("windows_current_user_sid is only available on Windows.")

    def windows_set_private_dir_dacl(path: Path) -> None:
        raise NotImplementedError("windows_set_private_dir_dacl is only available on Windows.")

    def windows_inspect_path_security(path: Path) -> tuple[str, list[tuple[str, int]] | None]:
        raise NotImplementedError("windows_inspect_path_security is only available on Windows.")

    def windows_verify_owner_and_private_dacl(
        path: Path,
        *,
        is_dir: bool,
        error_cls: type[Exception],
    ) -> None:
        raise NotImplementedError(
            "windows_verify_owner_and_private_dacl is only available on Windows."
        )


def harden_private_dir(path: Path) -> None:
    """Restrict an existing directory to the current user (mode 0o700 on POSIX, protected DACL on Windows)."""
    if IS_WINDOWS:
        windows_set_private_dir_dacl(path)
    else:
        os.chmod(path, 0o700)


def create_private_dir(path: Path, *, parents: bool = False, exist_ok: bool = False) -> None:
    """Create a directory and immediately apply private current-user permissions."""
    if parents:
        path.mkdir(parents=True, mode=0o700, exist_ok=exist_ok)
    else:
        if exist_ok and path.exists():
            pass
        else:
            os.mkdir(path, mode=0o700)
    harden_private_dir(path)


__all__ = [
    "ACCESS_ALLOWED_ACE_TYPE",
    "ACCESS_ALLOWED_CALLBACK_ACE_TYPE",
    "ACCESS_ALLOWED_CALLBACK_OBJECT_ACE_TYPE",
    "ACCESS_ALLOWED_COMPOUND_ACE_TYPE",
    "ACCESS_ALLOWED_OBJECT_ACE_TYPE",
    "ACCESS_DENIED_ACE_TYPE",
    "ACCESS_DENIED_CALLBACK_ACE_TYPE",
    "ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE",
    "ACCESS_DENIED_OBJECT_ACE_TYPE",
    "IS_WINDOWS",
    "can_create_symlink",
    "classify_windows_ace",
    "create_private_dir",
    "harden_private_dir",
    "is_reparse_or_symlink",
    "is_stat_reparse_or_symlink",
    "windows_current_user_sid",
    "windows_inspect_path_security",
    "windows_set_private_dir_dacl",
    "windows_verify_owner_and_private_dacl",
]
