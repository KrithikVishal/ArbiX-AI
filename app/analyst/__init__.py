"""Read-only external AI analyst for ArbiX AI (Milestones 9.1–9.2).

Uses ``app.database.read_only_connection.ReadOnlyDatabaseConnection`` and
``app.analytics.service.AnalyticsService`` directly. Contains no LLM APIs,
no MCP server, and no write operations.
"""

from app.analyst.builders import ALL_SECTIONS, CORE_M91_SECTIONS, build_analyst_report_bundle
from app.analyst.data_access import (
    AnalystDataAccess,
    AnalystReadResult,
    database_protected_paths,
    validate_utc_period,
)
from app.analyst.exceptions import (
    AnalystConfigError,
    AnalystDataError,
    AnalystError,
    AnalystOutputError,
)
from app.analyst.instructions import (
    ANALYST_SYSTEM_INSTRUCTIONS,
    PERSISTENT_PROJECT_RULES_MARKDOWN,
    UNTRUSTED_DATA_PREAMBLE,
)
from app.analyst.models import (
    ANALYST_REPORT_SCHEMA_VERSION,
    EXECUTED_RISK_SCOPE_NOTE,
    INDEPENDENT_TX_WARNING,
    NO_DATABASE_READS_WARNING,
    SCAN_FILE_SCHEMA_VERSION,
    AnalystExecutionSection,
    AnalystFeesSection,
    AnalystHistorySection,
    AnalystPositionsSection,
    AnalystProfitabilitySection,
    AnalystReportBundle,
    AnalystReportMetadata,
    AnalystRiskSection,
    AnalystSummarySection,
    ExecutedRiskAssessmentRecord,
    RejectedScanOpportunityRecord,
    ScanFileEnvelope,
    ScanHistoryAvailability,
    SectionProvenance,
    SnapshotConsistencyMetadata,
)
from app.analyst.output_writer import validate_format_extension, write_report_atomically
from app.analyst.renderers import escape_md_cell, render_json_report, render_markdown_report
from app.analyst.scan_loader import (
    DEFAULT_MAX_SCAN_FILE_BYTES,
    DEFAULT_MAX_SCAN_RECORDS,
    load_scan_file,
    parse_strict_json_decimal,
)

__all__ = [
    "ALL_SECTIONS",
    "ANALYST_REPORT_SCHEMA_VERSION",
    "ANALYST_SYSTEM_INSTRUCTIONS",
    "AnalystConfigError",
    "AnalystDataAccess",
    "AnalystDataError",
    "AnalystError",
    "AnalystExecutionSection",
    "AnalystFeesSection",
    "AnalystHistorySection",
    "AnalystOutputError",
    "AnalystPositionsSection",
    "AnalystProfitabilitySection",
    "AnalystReadResult",
    "AnalystReportBundle",
    "AnalystReportMetadata",
    "AnalystRiskSection",
    "AnalystSummarySection",
    "CORE_M91_SECTIONS",
    "DEFAULT_MAX_SCAN_FILE_BYTES",
    "DEFAULT_MAX_SCAN_RECORDS",
    "EXECUTED_RISK_SCOPE_NOTE",
    "ExecutedRiskAssessmentRecord",
    "INDEPENDENT_TX_WARNING",
    "NO_DATABASE_READS_WARNING",
    "PERSISTENT_PROJECT_RULES_MARKDOWN",
    "RejectedScanOpportunityRecord",
    "SCAN_FILE_SCHEMA_VERSION",
    "ScanFileEnvelope",
    "ScanHistoryAvailability",
    "SectionProvenance",
    "SnapshotConsistencyMetadata",
    "UNTRUSTED_DATA_PREAMBLE",
    "build_analyst_report_bundle",
    "database_protected_paths",
    "escape_md_cell",
    "load_scan_file",
    "parse_strict_json_decimal",
    "render_json_report",
    "render_markdown_report",
    "validate_format_extension",
    "validate_utc_period",
    "write_report_atomically",
]
