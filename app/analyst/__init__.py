"""Read-only external AI analyst core for ArbiX AI (Milestone 9.1).

Uses ``app.database.read_only_connection.ReadOnlyDatabaseConnection`` and
``app.analytics.service.AnalyticsService`` directly. Contains no LLM APIs,
no renderers, no CLI, no scan ingestion, and no write operations.
"""

from app.analyst.builders import build_analyst_report_bundle
from app.analyst.data_access import AnalystDataAccess, AnalystReadResult, validate_utc_period
from app.analyst.exceptions import AnalystConfigError, AnalystDataError, AnalystError
from app.analyst.models import (
    ANALYST_REPORT_SCHEMA_VERSION,
    INDEPENDENT_TX_WARNING,
    AnalystExecutionSection,
    AnalystFeesSection,
    AnalystHistorySection,
    AnalystPositionsSection,
    AnalystProfitabilitySection,
    AnalystReportBundle,
    AnalystReportMetadata,
    AnalystSummarySection,
    SectionProvenance,
    SnapshotConsistencyMetadata,
)

__all__ = [
    "ANALYST_REPORT_SCHEMA_VERSION",
    "AnalystConfigError",
    "AnalystDataAccess",
    "AnalystDataError",
    "AnalystError",
    "AnalystExecutionSection",
    "AnalystFeesSection",
    "AnalystHistorySection",
    "AnalystPositionsSection",
    "AnalystProfitabilitySection",
    "AnalystReadResult",
    "AnalystReportBundle",
    "AnalystReportMetadata",
    "AnalystSummarySection",
    "INDEPENDENT_TX_WARNING",
    "SectionProvenance",
    "SnapshotConsistencyMetadata",
    "build_analyst_report_bundle",
    "validate_utc_period",
]
