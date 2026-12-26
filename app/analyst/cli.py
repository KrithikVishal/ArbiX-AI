"""Safe read-only CLI for the ArbiX AI external AI analyst (Milestone 9.2).

Usage:
    python -m app.analyst list-portfolios --db path/to/arbix.db
    python -m app.analyst report --db path/to/arbix.db --portfolio pf-1 \
        --format json --output report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

from app.analyst.builders import ALL_SECTIONS, build_analyst_report_bundle
from app.analyst.data_access import AnalystDataAccess
from app.analyst.exceptions import AnalystConfigError, AnalystError
from app.analyst.models import SectionName
from app.analyst.output_writer import write_report_atomically
from app.analyst.renderers import render_json_report, render_markdown_report
from app.analytics.exceptions import AnalyticsError
from app.data.models import _normalize_utc_timestamp


def _parse_utc_arg(raw: str | None, name: str) -> datetime | None:
    if raw is None:
        return None
    try:
        return _normalize_utc_timestamp(raw)
    except ValueError as exc:
        raise AnalystConfigError(f"INVALID_TIMESTAMP: --{name} must be a valid UTC ISO-8601 timestamp.") from exc


def _parse_sections_arg(raw: str) -> tuple[SectionName, ...]:
    cleaned = raw.strip().lower()
    if cleaned == "all":
        return ALL_SECTIONS
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts:
        raise AnalystConfigError("INVALID_SECTIONS: --sections cannot be empty.")
    valid = set(ALL_SECTIONS)
    unknown = [p for p in parts if p not in valid]
    if unknown:
        raise AnalystConfigError(
            f"INVALID_SECTIONS: unknown section(s) {unknown}. Allowed: {list(ALL_SECTIONS)} or 'all'."
        )
    return tuple(parts)  # type: ignore[return-value]


def _resolve_db_path(explicit_db: str | None) -> Path:
    if explicit_db is None or not explicit_db.strip():
        raise AnalystConfigError("DATABASE_CONFIG_INVALID: --db path is required.")
    raw = explicit_db.strip()
    if raw.startswith("sqlite:///"):
        raw = raw[len("sqlite:///") :]
    elif raw.startswith("sqlite://"):
        raise AnalystConfigError("DATABASE_MEMORY_UNSUPPORTED: only file-backed SQLite paths are supported.")
    return Path(raw).expanduser()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.analyst",
        description="Read-only ArbiX AI external analyst report generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-portfolios", help="List persisted portfolio IDs (read-only).")
    p_list.add_argument("--db", required=True, help="Path to existing SQLite database file.")

    p_rep = sub.add_parser("report", help="Generate an exact-Decimal JSON or Markdown report.")
    p_rep.add_argument("--db", required=True, help="Path to existing SQLite database file.")
    p_rep.add_argument("--portfolio", required=True, help="Target portfolio ID.")
    p_rep.add_argument(
        "--format",
        choices=("json", "markdown", "md"),
        default="json",
        help="Report output format (default: json).",
    )
    p_rep.add_argument(
        "--output",
        required=True,
        help="Destination file path (must match --format extension; will not overwrite without --force).",
    )
    p_rep.add_argument(
        "--force",
        action="store_true",
        help="Allow atomic overwrite of an existing non-protected output file.",
    )
    p_rep.add_argument("--since", default=None, help="Optional UTC ISO-8601 period start.")
    p_rep.add_argument("--until", default=None, help="Optional UTC ISO-8601 period end.")
    p_rep.add_argument(
        "--sections",
        default="all",
        help="Comma-separated section names or 'all' (default: all).",
    )
    p_rep.add_argument(
        "--scan-file",
        default=None,
        help="Optional external rejected-opportunity scan JSON file (strictly validated).",
    )
    p_rep.add_argument(
        "--include-snapshots",
        action="store_true",
        help="Include per-entry historical balance snapshots.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        db_path = _resolve_db_path(args.db)
        with AnalystDataAccess(db_path) as da:
            if args.command == "list-portfolios":
                ids = da.list_portfolio_ids()
                sys.stdout.write(json.dumps({"portfolio_ids": ids}, indent=2) + "\n")
                return 0

            since_dt = _parse_utc_arg(args.since, "since")
            until_dt = _parse_utc_arg(args.until, "until")
            sections = _parse_sections_arg(args.sections)

            bundle = build_analyst_report_bundle(
                da,
                args.portfolio,
                since=since_dt,
                until=until_dt,
                include_snapshots=bool(args.include_snapshots),
                sections=sections,
                scan_file=args.scan_file,
            )

            protected = list(da.protected_paths)
            if args.scan_file is not None:
                protected.append(Path(args.scan_file).expanduser().resolve(strict=False))

            fmt = args.format.lower()
            content = render_json_report(bundle) if fmt == "json" else render_markdown_report(bundle)
            written = write_report_atomically(
                args.output,
                content,
                output_format=fmt,  # type: ignore[arg-type]
                force=bool(args.force),
                protected_paths=protected,
            )
            sys.stdout.write(f"{written}\n")
            return 0
    except (AnalystError, AnalyticsError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
