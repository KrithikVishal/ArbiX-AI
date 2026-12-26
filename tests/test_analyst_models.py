"""Unit tests for immutable Milestone 9.1 analyst models and exceptions."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from app.analyst.exceptions import AnalystDataError
from app.analyst.models import (
    ANALYST_REPORT_SCHEMA_VERSION,
    INDEPENDENT_TX_WARNING,
    AnalystFeesSection,
    AnalystReportMetadata,
    SectionProvenance,
    SnapshotConsistencyMetadata,
)

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_analyst_data_error_details_are_deeply_immutable() -> None:
    raw = {"outer": ["a", "b"], "nested": {"k": Decimal("1.25")}}
    err = AnalystDataError("INVALID", details=raw)
    raw["outer"].append("c")
    raw["nested"]["k"] = Decimal("999")

    assert isinstance(err.details, MappingProxyType)
    assert err.details["outer"] == ("a", "b")
    assert err.details["nested"]["k"] == Decimal("1.25")
    with pytest.raises(TypeError):
        err.details["new"] = "x"  # type: ignore[index]


def test_section_provenance_validation_and_immutability() -> None:
    ok = SectionProvenance(
        section_name="summary",
        source="sqlite_analytics_service",
        retrieved_at_utc=T0,
        section_read_sequence=1,
        available=True,
    )
    with pytest.raises(ValidationError):
        ok.available = False  # type: ignore[misc]

    with pytest.raises(ValidationError, match="retrieved_at_utc"):
        SectionProvenance(
            section_name="summary",
            source="sqlite_analytics_service",
            available=True,
        )

    with pytest.raises(ValidationError, match="unavailable_reason"):
        SectionProvenance(
            section_name="history",
            source="unavailable",
            available=False,
        )

    unavail = SectionProvenance(
        section_name="history",
        source="unavailable",
        available=False,
        unavailable_reason="MISSING_HISTORY",
    )
    assert unavail.available is False


def test_snapshot_consistency_metadata_invariants() -> None:
    with pytest.raises(ValidationError, match="is_atomic_snapshot"):
        SnapshotConsistencyMetadata(
            mode="independent_read_transactions",
            is_atomic_snapshot=True,
            distinct_read_transactions=4,
            warning=INDEPENDENT_TX_WARNING,
        )

    with pytest.raises(ValidationError, match="non-empty warning"):
        SnapshotConsistencyMetadata(
            mode="independent_read_transactions",
            is_atomic_snapshot=False,
            distinct_read_transactions=4,
            warning="   ",
        )

    meta = AnalystReportMetadata(
        generated_at_utc=T0,
        portfolio_id="pf-1",
        database_path="/tmp/test.db",
        snapshot_consistency=SnapshotConsistencyMetadata(
            mode="independent_read_transactions",
            is_atomic_snapshot=False,
            distinct_read_transactions=4,
            warning=INDEPENDENT_TX_WARNING,
        ),
    )
    assert meta.report_schema_version == ANALYST_REPORT_SCHEMA_VERSION
    assert meta.trading_mode == "paper"
    assert meta.trust_boundary == "untrusted_external_data"

    # no_database_reads mode invariants.
    with pytest.raises(ValidationError, match="distinct_read_transactions must be 0"):
        SnapshotConsistencyMetadata(
            mode="no_database_reads",
            is_atomic_snapshot=False,
            distinct_read_transactions=1,
            warning="no reads",
        )
    with pytest.raises(ValidationError, match="is_atomic_snapshot must be False"):
        SnapshotConsistencyMetadata(
            mode="no_database_reads",
            is_atomic_snapshot=True,
            distinct_read_transactions=0,
            warning="no reads",
        )

    # single_transaction mode invariants.
    with pytest.raises(ValidationError, match="distinct_read_transactions must be 1"):
        SnapshotConsistencyMetadata(
            mode="single_transaction",
            is_atomic_snapshot=True,
            distinct_read_transactions=0,
        )
    with pytest.raises(ValidationError, match="is_atomic_snapshot must be True"):
        SnapshotConsistencyMetadata(
            mode="single_transaction",
            is_atomic_snapshot=False,
            distinct_read_transactions=1,
            warning="not atomic",
        )

    # independent_read_transactions requires >= 2.
    with pytest.raises(ValidationError, match="must be >= 2"):
        SnapshotConsistencyMetadata(
            mode="independent_read_transactions",
            is_atomic_snapshot=False,
            distinct_read_transactions=1,
            warning=INDEPENDENT_TX_WARNING,
        )


def test_fees_section_exact_decimal_json_serialization_and_currency_isolation() -> None:
    fees = AnalystFeesSection(
        data_status="available",
        period_filter_semantics="filters fill fees",
        fees_by_currency=MappingProxyType({"BTC": Decimal("0.00012345"), "USDT": Decimal("12.3400")}),
        buy_fees_by_currency=MappingProxyType({"BTC": Decimal("0.00012345")}),
        sell_fees_by_currency=MappingProxyType({"USDT": Decimal("12.3400")}),
        exchange_fees=MappingProxyType(
            {"binance": MappingProxyType({"BTC": Decimal("0.00012345"), "USDT": Decimal("12.3400")})}
        ),
    )
    dumped = fees.model_dump(mode="json")
    assert dumped["fees_by_currency"] == {"BTC": "0.00012345", "USDT": "12.3400"}
    assert dumped["exchange_fees"] == {"binance": {"BTC": "0.00012345", "USDT": "12.3400"}}
    assert isinstance(dumped["fees_by_currency"]["BTC"], str)
    assert isinstance(dumped["fees_by_currency"]["USDT"], str)
