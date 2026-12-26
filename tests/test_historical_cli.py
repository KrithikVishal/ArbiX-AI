"""CLI and AST import-boundary tests for Milestone 10.1 app/historical/."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from app.historical.cli import main
from tests.test_historical_store_and_importer import _sample_records, _write_jsonl


def test_historical_has_no_forbidden_imports() -> None:
    forbidden = (
        "app.exchanges",
        "app.trading",
        "app.risk",
        "app.strategies",
        "app.dashboard",
        "app.analyst",
        "app.database.persistence_service",
        "app.database.connection",
        "streamlit",
    )
    for py_file in sorted(Path("app/historical").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{py_file} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{py_file} imports {alias.name}"


def test_historical_cli_import_validate_and_inspect(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = _write_jsonl(tmp_path / "events.jsonl", _sample_records())
    root = tmp_path / "hist_root"

    rc = main(
        [
            "import",
            "--input",
            str(src),
            "--output-root",
            str(root),
            "--dataset-id",
            "ds-cli",
            "--fidelity",
            "orderbook_l2_snapshot",
            "--availability-mode",
            "arrival_time",
        ]
    )
    assert rc == 0
    imp_out = json.loads(capsys.readouterr().out)
    assert imp_out["total_records"] == 2
    assert imp_out["partitions"] == 2

    rc_val = main(["validate", "--root", str(root), "--dataset-id", "ds-cli", "--stream-check"])
    assert rc_val == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True
    assert val_out["streamed_records"] == 2

    rc_ins = main(["inspect", "--root", str(root), "--dataset-id", "ds-cli"])
    assert rc_ins == 0
    ins_out = json.loads(capsys.readouterr().out)
    assert ins_out["fidelity_tier"] == "orderbook_l2_snapshot"
    assert ins_out["availability_mode"] == "arrival_time"

    rc_missing = main(["validate", "--root", str(root), "--dataset-id", "does-not-exist"])
    assert rc_missing == 1
    assert "DATASET_NOT_FOUND" in capsys.readouterr().err
