"""Safe, atomic, collision-protected report output writer (Milestone 9.2).

Safety guarantees:
- Validates strict agreement between selected output format and file extension.
- Resolves output and protected paths before any collision checks.
- Rejects targets equal to OR hard-linked (``os.path.samefile``) to the SQLite
  database, WAL, SHM, journal, or input scan JSON file — even with ``--force``.
- Refuses to overwrite existing files by default (requires explicit ``force=True``).
- Refuses to create arbitrary parent directories.
- Writes atomically via a same-directory temp file with ``flush()`` + ``os.fsync()``,
  using ``os.link`` when ``force=False`` (TOCTOU-safe) and ``os.replace`` when
  ``force=True``. Always removes temp files on failure.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from app.analyst.exceptions import AnalystOutputError

OutputFormat = Literal["json", "markdown", "md"]

_ALLOWED_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "json": (".json",),
    "markdown": (".md", ".markdown"),
    "md": (".md", ".markdown"),
}


def validate_format_extension(output_path: Path, output_format: str) -> None:
    """Require output filename extension to match the chosen report format."""
    fmt = output_format.strip().lower()
    allowed = _ALLOWED_EXTENSIONS.get(fmt)
    if allowed is None:
        raise AnalystOutputError(
            f"OUTPUT_FORMAT_INVALID: unsupported output format '{output_format}'."
        )
    suffix = output_path.suffix.lower()
    if suffix not in allowed:
        raise AnalystOutputError(
            f"OUTPUT_FORMAT_EXTENSION_MISMATCH: format '{fmt}' requires extension "
            f"{allowed}, got '{suffix or '(none)'}' for '{output_path}'."
        )


def _check_protected_target(target: Path, protected_paths: Iterable[Path]) -> None:
    resolved_target = target.resolve(strict=False)
    for protected in protected_paths:
        resolved_protected = protected.resolve(strict=False)
        if resolved_target == resolved_protected:
            raise AnalystOutputError(
                f"OUTPUT_PATH_PROTECTED: refusing to write report to protected path '{protected}'."
            )
        if target.exists() and protected.exists():
            try:
                if os.path.samefile(target, protected):
                    raise AnalystOutputError(
                        f"OUTPUT_PATH_PROTECTED: output target '{target}' refers to the same "
                        f"underlying file as protected path '{protected}'."
                    )
            except OSError as exc:
                raise AnalystOutputError(
                    f"OUTPUT_IDENTITY_CHECK_FAILED: unable to verify file identity for '{target}'."
                ) from exc


def write_report_atomically(
    output_path: str | Path,
    content: str,
    *,
    output_format: OutputFormat,
    force: bool = False,
    protected_paths: Iterable[Path] = (),
) -> Path:
    """Safely and atomically write a rendered report to ``output_path``."""
    raw_path = Path(output_path).expanduser()
    resolved = raw_path.resolve(strict=False)

    validate_format_extension(resolved, output_format)
    _check_protected_target(resolved, protected_paths)

    if resolved.exists() and not resolved.is_file():
        raise AnalystOutputError(
            f"OUTPUT_PATH_NOT_REGULAR_FILE: '{resolved}' exists and is not a regular file."
        )

    parent = resolved.parent
    if not parent.exists() or not parent.is_dir():
        raise AnalystOutputError(
            f"OUTPUT_PARENT_MISSING: parent directory '{parent}' does not exist."
        )

    if resolved.exists() and not force:
        raise AnalystOutputError(
            f"OUTPUT_FILE_EXISTS: '{resolved}' already exists (pass --force to overwrite)."
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=parent,
            prefix=".arbix-report-",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())

        if force:
            # Re-check protected identity immediately before atomic replacement.
            _check_protected_target(resolved, protected_paths)
            os.replace(tmp_path, resolved)
            tmp_path = None
        else:
            try:
                os.link(tmp_path, resolved)
            except FileExistsError as exc:
                raise AnalystOutputError(
                    f"OUTPUT_FILE_EXISTS: '{resolved}' already exists (pass --force to overwrite)."
                ) from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return resolved
