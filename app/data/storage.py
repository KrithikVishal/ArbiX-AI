"""Local structured JSON storage for collected market-data snapshots."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from app.data.collector import CollectionSnapshot

DEFAULT_SNAPSHOT_DIR = Path("data") / "snapshots"


class SnapshotStorage:
    """Persists and loads validated CollectionSnapshot records as JSON files.

    Uses atomic write-then-replace so interrupted writes do not leave corrupt
    snapshot files on disk. Decimal values are serialized as exact strings.
    """

    def __init__(self, base_dir: Path | str = DEFAULT_SNAPSHOT_DIR) -> None:
        self.base_dir = Path(base_dir)

    def save_snapshot(
        self,
        snapshot: CollectionSnapshot,
        *,
        filename: str | None = None,
    ) -> Path:
        """Write a CollectionSnapshot to disk atomically and return its path."""
        self.base_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            stamp = snapshot.collected_at.strftime("%Y%m%dT%H%M%S_%fZ")
            filename = f"snapshot_{stamp}.json"

        target_path = self.base_dir / filename
        serialized = json.dumps(
            snapshot.model_dump(mode="json"),
            indent=2,
            ensure_ascii=False,
        )

        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.base_dir),
            prefix=".tmp_",
            suffix=".json",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(serialized)
            os.replace(tmp_name, target_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return target_path

    def load_snapshot(self, path: Path | str) -> CollectionSnapshot:
        """Load and re-validate a saved CollectionSnapshot from disk."""
        raw = Path(path).read_text(encoding="utf-8")
        return CollectionSnapshot.model_validate_json(raw)

    def load_latest_snapshot(self) -> tuple[Path, CollectionSnapshot]:
        """Load the most recent snapshot JSON file from ``base_dir``.

        Raises:
            FileNotFoundError: If ``base_dir`` does not exist or contains no snapshots.
        """
        if not self.base_dir.is_dir():
            raise FileNotFoundError(f"Snapshot directory does not exist: {self.base_dir}")
        candidates = sorted(self.base_dir.glob("snapshot_*.json"))
        if not candidates:
            raise FileNotFoundError(f"No snapshot files found in: {self.base_dir}")
        latest_path = candidates[-1]
        return latest_path, self.load_snapshot(latest_path)
