"""CLI, atomic output, hard-link protection, overwrite, and WAL tests (Milestone 9.2)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.analyst.cli import main
from app.analyst.exceptions import AnalystOutputError
from app.analyst.output_writer import write_report_atomically
from tests.test_analyst_builders import _seed_trading_db


def test_output_writer_safety_and_hard_link_protection(tmp_path: Path) -> None:
    db_file = tmp_path / "arbix.db"
    wal_file = tmp_path / "arbix.db-wal"
    shm_file = tmp_path / "arbix.db-shm"
    jrn_file = tmp_path / "arbix.db-journal"
    scan_file = tmp_path / "scan.json"
    for p in (db_file, wal_file, shm_file, jrn_file, scan_file):
        p.write_text("protected", encoding="utf-8")

    protected = (db_file, wal_file, shm_file, jrn_file, scan_file)

    # Format / extension mismatch rejected.
    with pytest.raises(AnalystOutputError, match="OUTPUT_FORMAT_EXTENSION_MISMATCH"):
        write_report_atomically(tmp_path / "bad.txt", "{}", output_format="json")
    with pytest.raises(AnalystOutputError, match="OUTPUT_FORMAT_EXTENSION_MISMATCH"):
        write_report_atomically(tmp_path / "bad.json", "# hi", output_format="markdown")

    # Missing parent directory is NOT created.
    missing_parent_out = tmp_path / "no_such_dir" / "report.json"
    with pytest.raises(AnalystOutputError, match="OUTPUT_PARENT_MISSING"):
        write_report_atomically(missing_parent_out, "{}", output_format="json")
    assert not missing_parent_out.parent.exists()

    # Protected paths rejected even with force=True.
    with pytest.raises(AnalystOutputError, match="OUTPUT_PATH_PROTECTED"):
        write_report_atomically(scan_file, "{}", output_format="json", force=True, protected_paths=protected)

    # Hard link pointing to protected DB rejected even with force=True and .json extension!
    hard_link_to_db = tmp_path / "report_link.json"
    os.link(db_file, hard_link_to_db)
    with pytest.raises(AnalystOutputError, match="OUTPUT_PATH_PROTECTED"):
        write_report_atomically(
            hard_link_to_db,
            "{}",
            output_format="json",
            force=True,
            protected_paths=protected,
        )
    assert db_file.read_text(encoding="utf-8") == "protected"

    # Default no-overwrite, then explicit force overwrite.
    out_file = tmp_path / "report.json"
    write_report_atomically(out_file, '{"v":1}\n', output_format="json")
    assert out_file.read_text(encoding="utf-8") == '{"v":1}\n'

    with pytest.raises(AnalystOutputError, match="OUTPUT_FILE_EXISTS"):
        write_report_atomically(out_file, '{"v":2}\n', output_format="json", force=False)
    assert out_file.read_text(encoding="utf-8") == '{"v":1}\n'

    write_report_atomically(out_file, '{"v":2}\n', output_format="json", force=True)
    assert out_file.read_text(encoding="utf-8") == '{"v":2}\n'

    # Ensure no temporary files left behind.
    assert not list(tmp_path.glob(".arbix-report-*.tmp"))


def test_cli_list_and_report_with_uncheckpointed_wal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli_wal.db"
    writer = _seed_trading_db(db_path, "pf-cli")
    try:
        # list-portfolios reads uncheckpointed WAL.
        rc = main(["list-portfolios", "--db", str(db_path)])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out == {"portfolio_ids": ["pf-cli"]}

        # Full JSON report without scan file marks scan history unavailable.
        json_out = tmp_path / "full.json"
        rc = main(
            [
                "report",
                "--db",
                str(db_path),
                "--portfolio",
                "pf-cli",
                "--format",
                "json",
                "--output",
                str(json_out),
            ]
        )
        assert rc == 0
        _ = capsys.readouterr()
        payload = json.loads(json_out.read_text(encoding="utf-8"))
        assert payload["risk"]["scan_history_availability"]["status"] == "unavailable"
        assert payload["risk"]["scan_history_availability"]["reason"] == "NO_SCAN_FILE_PROVIDED"
        assert len(payload["risk"]["executed_risk_assessments"]) == 2
        assert payload["metadata"]["snapshot_consistency"]["is_atomic_snapshot"] is False

        # Overwrite blocked by default.
        rc_block = main(
            [
                "report",
                "--db",
                str(db_path),
                "--portfolio",
                "pf-cli",
                "--format",
                "json",
                "--output",
                str(json_out),
            ]
        )
        assert rc_block == 1
        assert "OUTPUT_FILE_EXISTS" in capsys.readouterr().err

        # Single-section Markdown report with --force overwrite.
        md_out = tmp_path / "summary.md"
        rc_md = main(
            [
                "report",
                "--db",
                str(db_path),
                "--portfolio",
                "pf-cli",
                "--format",
                "markdown",
                "--sections",
                "summary",
                "--output",
                str(md_out),
            ]
        )
        assert rc_md == 0
        md_text = md_out.read_text(encoding="utf-8")
        assert "## Portfolio Summary" in md_text
        assert "## Profitability" not in md_text
        assert "Atomic Snapshot | True" in md_text
    finally:
        writer.close()
