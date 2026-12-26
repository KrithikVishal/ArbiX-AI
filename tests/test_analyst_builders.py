"""Integration, semantics, provenance, and AST import-boundary tests for Milestone 9.1."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.analyst import (
    INDEPENDENT_TX_WARNING,
    AnalystConfigError,
    AnalystDataAccess,
    build_analyst_report_bundle,
)
from app.analytics.exceptions import AnalyticsDataError, PortfolioNotFoundError
from app.analytics.service import AnalyticsService
from app.database.connection import DatabaseConnection
from app.database.migrations import run_migrations
from app.database.persistence_service import PersistenceService
from app.database.read_only_connection import ReadOnlyDatabaseConnection
from app.risk.models import RiskAssessment
from app.trading.models import PaperExecution, PaperFill, PaperOrder
from app.trading.portfolio import PortfolioLedger

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
T1 = T0 + timedelta(seconds=10)
T2 = T0 + timedelta(seconds=20)
T3 = T0 + timedelta(seconds=30)
T4 = T0 + timedelta(seconds=40)


def _seed_trading_db(db_path: Path, portfolio_id: str = "pf-analyst") -> DatabaseConnection:
    """Seed a realistic WAL SQLite DB with buy/sell fills across two symbols & currencies."""
    db = DatabaseConnection(str(db_path))
    run_migrations(db)
    svc = PersistenceService(db)
    ledger = PortfolioLedger(
        portfolio_id,
        {
            "binance": {"USDT": Decimal("50000"), "EUR": Decimal("10000")},
        },
        created_at=T0,
    )
    svc.save_initial_portfolio(ledger)

    # Buy 0.5 BTC @ 60,000 USDT with 0.0005 BTC base fee -> net 0.4995 BTC, cost 30,000 USDT.
    o_buy_btc = PaperOrder(
        order_id="ord-buy-btc",
        opportunity_id="opp-1",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="buy",
        requested_quantity=Decimal("0.5"),
        status="filled",
        created_at=T1,
        updated_at=T1,
    )
    f_buy_btc = PaperFill(
        fill_id="fill-buy-btc",
        order_id="ord-buy-btc",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="buy",
        filled_quantity=Decimal("0.5"),
        fill_price=Decimal("60000"),
        fee_amount=Decimal("0.0005"),
        fee_currency="BTC",
        filled_at=T1,
    )
    # Sell 0.2 BTC @ 62,000 USDT with 12.40 USDT quote fee.
    o_sell_btc = PaperOrder(
        order_id="ord-sell-btc",
        opportunity_id="opp-1",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="sell",
        requested_quantity=Decimal("0.2"),
        status="filled",
        created_at=T2,
        updated_at=T2,
    )
    f_sell_btc = PaperFill(
        fill_id="fill-sell-btc",
        order_id="ord-sell-btc",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="sell",
        filled_quantity=Decimal("0.2"),
        fill_price=Decimal("62000"),
        fee_amount=Decimal("12.40"),
        fee_currency="USDT",
        filled_at=T2,
    )
    risk_1 = RiskAssessment(
        approved=True,
        risk_status="approved",
        rejection_reasons=(),
        evaluated_notional=Decimal("30000"),
        evaluated_net_profit=Decimal("387.60"),
        evaluated_net_return_percent=Decimal("1.292"),
        currency="USDT",
        evaluation_timestamp=T1,
    )
    exec_1 = PaperExecution(
        execution_id="exec-1",
        opportunity_id="opp-1",
        status="completed",
        risk_assessment=risk_1,
        orders=(o_buy_btc, o_sell_btc),
        fills=(f_buy_btc, f_sell_btc),
        started_at=T1,
        completed_at=T2,
    )
    cand_1 = PortfolioLedger(portfolio_id, {"binance": {"USDT": Decimal("50000"), "EUR": Decimal("10000")}}, created_at=T0)
    cand_1.apply_internal_state(ledger.export_internal_state())
    cand_1.settle_execution(exec_1)
    svc.persist_execution_with_candidate(live_ledger=ledger, candidate_ledger=cand_1, execution=exec_1)

    # Second symbol & quote currency (ETH/EUR) to verify strict currency/symbol isolation.
    o_buy_eth = PaperOrder(
        order_id="ord-buy-eth",
        opportunity_id="opp-2",
        exchange_id="binance",
        symbol="ETH/EUR",
        side="buy",
        requested_quantity=Decimal("2"),
        status="filled",
        created_at=T3,
        updated_at=T3,
    )
    f_buy_eth = PaperFill(
        fill_id="fill-buy-eth",
        order_id="ord-buy-eth",
        exchange_id="binance",
        symbol="ETH/EUR",
        side="buy",
        filled_quantity=Decimal("2"),
        fill_price=Decimal("2500"),
        fee_amount=Decimal("0.002"),
        fee_currency="ETH",
        filled_at=T3,
    )
    risk_2 = RiskAssessment(
        approved=True,
        risk_status="approved",
        rejection_reasons=(),
        evaluated_notional=Decimal("5000"),
        evaluated_net_profit=Decimal("50"),
        evaluated_net_return_percent=Decimal("1"),
        currency="EUR",
        evaluation_timestamp=T3,
    )
    exec_2 = PaperExecution(
        execution_id="exec-2",
        opportunity_id="opp-2",
        status="completed",
        risk_assessment=risk_2,
        orders=(o_buy_eth,),
        fills=(f_buy_eth,),
        started_at=T3,
        completed_at=T4,
    )
    cand_2 = PortfolioLedger(portfolio_id, {"binance": {"USDT": Decimal("50000"), "EUR": Decimal("10000")}}, created_at=T0)
    cand_2.apply_internal_state(ledger.export_internal_state())
    cand_2.settle_execution(exec_2)
    svc.persist_execution_with_candidate(live_ledger=ledger, candidate_ledger=cand_2, execution=exec_2)
    return db


def test_analyst_has_no_forbidden_imports() -> None:
    forbidden = (
        "app.database.persistence_service",
        "app.database.connection",
        "app.database.repositories",
        "app.database.migrations",
        "app.trading",
        "app.risk",
        "app.exchanges",
        "app.dashboard",
        "streamlit",
    )
    for py_file in sorted(Path("app/analyst").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{py_file} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{py_file} imports {alias.name}"


def test_build_analyst_report_bundle_semantics_and_no_duplication(tmp_path: Path) -> None:
    db_path = tmp_path / "analyst.db"
    # Leave WAL uncheckpointed to verify live WAL visibility.
    writer = _seed_trading_db(db_path, "pf-analyst")

    try:
        with AnalystDataAccess(db_path) as da, ReadOnlyDatabaseConnection(db_path) as ro:
            svc = AnalyticsService(ro)  # type: ignore[arg-type]
            ref_prof = svc.get_portfolio_profitability_report("pf-analyst")
            ref_exec = svc.get_execution_performance_report("pf-analyst")
            ref_hist = svc.get_historical_balance_report("pf-analyst", include_snapshots=False)

            bundle = build_analyst_report_bundle(da, "pf-analyst", now=T4)

        # Metadata & snapshot consistency guarantees.
        meta = bundle.metadata
        assert meta.portfolio_id == "pf-analyst"
        assert meta.trading_mode == "paper"
        assert meta.trust_boundary == "untrusted_external_data"
        assert meta.snapshot_consistency.mode == "independent_read_transactions"
        assert meta.snapshot_consistency.is_atomic_snapshot is False
        assert meta.snapshot_consistency.distinct_read_transactions == 4
        assert meta.snapshot_consistency.warning == INDEPENDENT_TX_WARNING

        # Per-section provenance & ordinal sequence (fees/positions share seq 2 with profitability).
        by_name = {s.section_name: s for s in meta.sections}
        assert set(by_name) == {"summary", "profitability", "fees", "positions", "execution", "history"}
        assert by_name["summary"].section_read_sequence == 1
        assert by_name["profitability"].section_read_sequence == 2
        assert by_name["fees"].section_read_sequence == 2
        assert by_name["positions"].section_read_sequence == 2
        assert by_name["execution"].section_read_sequence == 3
        assert by_name["history"].section_read_sequence == 4
        assert all(s.retrieved_at_utc is not None and s.retrieved_at_utc.tzinfo == timezone.utc for s in meta.sections)

        # Exact delegation to AnalyticsService (zero duplicated calculations).
        assert bundle.profitability is not None
        assert bundle.profitability.report == ref_prof
        assert bundle.profitability.unrealized_pnl_available is False
        assert bundle.profitability.unrealized_pnl_status == "unavailable"
        assert bundle.profitability.data_status == "partial"

        assert bundle.execution is not None
        assert bundle.execution.report == ref_exec

        assert bundle.history is not None
        assert bundle.history.report == ref_hist
        assert bundle.history.report.reconciliation.reconciled is True

        # Strict currency isolation in fees section (BTC, ETH, USDT kept separate).
        assert bundle.fees is not None
        assert dict(bundle.fees.fees_by_currency) == dict(ref_prof.fees_by_currency)
        assert set(bundle.fees.fees_by_currency.keys()) == {"BTC", "ETH", "USDT"}
        assert dict(bundle.fees.buy_fees_by_currency) == {"BTC": Decimal("0.0005"), "ETH": Decimal("0.002")}
        assert dict(bundle.fees.sell_fees_by_currency) == {"USDT": Decimal("12.40")}

        # Strict symbol isolation in positions section + unrealized P&L unavailable.
        assert bundle.positions is not None
        assert {p.symbol for p in bundle.positions.positions} == {"BTC/USDT", "ETH/EUR"}
        assert bundle.positions.unrealized_pnl_available is False
        assert bundle.positions.unrealized_pnl_status == "unavailable"
        assert all(p.unrealized_pnl is None for p in bundle.positions.positions)

        # Exact Decimal JSON serialization check.
        json_payload = bundle.model_dump(mode="json")
        assert isinstance(json_payload["fees"]["fees_by_currency"]["BTC"], str)
        assert isinstance(json_payload["fees"]["fees_by_currency"]["USDT"], str)
        assert json_payload["metadata"]["snapshot_consistency"]["is_atomic_snapshot"] is False
    finally:
        writer.close()


def test_analyst_period_guard_and_errors(tmp_path: Path) -> None:
    missing = tmp_path / "nope.db"
    with pytest.raises(AnalystConfigError, match="DATABASE_NOT_FOUND"):
        AnalystDataAccess(missing)
    assert not missing.exists()

    db_path = tmp_path / "guard.db"
    writer = _seed_trading_db(db_path, "pf-guard")
    try:
        with AnalystDataAccess(db_path) as da:
            spy_prof = MagicMock(wraps=da._analytics.get_portfolio_profitability_report)
            da._analytics.get_portfolio_profitability_report = spy_prof  # type: ignore[method-assign]

            with pytest.raises(AnalyticsDataError, match="INVALID_PERIOD"):
                build_analyst_report_bundle(da, "pf-guard", since=T3, until=T1)
            spy_prof.assert_not_called()

            with pytest.raises(PortfolioNotFoundError):
                build_analyst_report_bundle(da, "does-not-exist")
    finally:
        writer.close()


def test_snapshot_provenance_accounting_regressions(tmp_path: Path) -> None:
    """Milestone 9.2.1 regression coverage for distinct_read_transactions vs section_read_sequence."""
    import json

    from app.analyst import ALL_SECTIONS, NO_DATABASE_READS_WARNING

    db_path = tmp_path / "prov.db"
    writer = _seed_trading_db(db_path, "pf-prov")
    scan_path = tmp_path / "scan.json"
    scan_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "scanned_at_utc": "2026-09-01T12:00:00+00:00",
                "rejected_opportunities": [
                    {
                        "opportunity_id": "opp-rej-prov",
                        "strategy": "triangular",
                        "exchange_ids": ["binance"],
                        "reason_codes": ["BELOW_MIN_PROFIT"],
                        "evaluated_at_utc": "2026-09-01T12:00:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    try:
        with AnalystDataAccess(db_path) as da:
            # 1. Full report without scan file: exactly 5 SQLite reads.
            full_no_scan = build_analyst_report_bundle(
                da,
                "pf-prov",
                sections=ALL_SECTIONS,
                scan_file=None,
                now=T4,
            )
            sc1 = full_no_scan.metadata.snapshot_consistency
            assert sc1.mode == "independent_read_transactions"
            assert sc1.is_atomic_snapshot is False
            assert sc1.distinct_read_transactions == 5
            assert sc1.warning == INDEPENDENT_TX_WARNING
            by_name_1 = {s.section_name: s for s in full_no_scan.metadata.sections}
            assert by_name_1["summary"].section_read_sequence == 1
            assert by_name_1["profitability"].section_read_sequence == 2
            assert by_name_1["fees"].section_read_sequence == 2
            assert by_name_1["positions"].section_read_sequence == 2
            assert by_name_1["execution"].section_read_sequence == 3
            assert by_name_1["history"].section_read_sequence == 4
            assert by_name_1["risk_executed"].section_read_sequence == 5
            assert by_name_1["risk_scan_rejected"].available is False
            assert by_name_1["risk_scan_rejected"].section_read_sequence is None

            # 2. Full report WITH scan file: STILL 5 SQLite reads; scan gets section ordinal 6.
            full_with_scan = build_analyst_report_bundle(
                da,
                "pf-prov",
                sections=ALL_SECTIONS,
                scan_file=scan_path,
                now=T4,
            )
            sc2 = full_with_scan.metadata.snapshot_consistency
            assert sc2.mode == "independent_read_transactions"
            assert sc2.is_atomic_snapshot is False
            assert sc2.distinct_read_transactions == 5
            assert sc2.warning == INDEPENDENT_TX_WARNING
            by_name_2 = {s.section_name: s for s in full_with_scan.metadata.sections}
            assert by_name_2["summary"].section_read_sequence == 1
            assert by_name_2["profitability"].section_read_sequence == 2
            assert by_name_2["fees"].section_read_sequence == 2
            assert by_name_2["positions"].section_read_sequence == 2
            assert by_name_2["execution"].section_read_sequence == 3
            assert by_name_2["history"].section_read_sequence == 4
            assert by_name_2["risk_executed"].section_read_sequence == 5
            assert by_name_2["risk_scan_rejected"].source == "scan_json_file"
            assert by_name_2["risk_scan_rejected"].section_read_sequence == 6

            # 3. Scan-only report WITH scan file: 0 SQLite reads -> no_database_reads.
            scan_only_with = build_analyst_report_bundle(
                da,
                "pf-prov",
                sections=("risk_scan_rejected",),
                scan_file=scan_path,
                now=T4,
            )
            sc3 = scan_only_with.metadata.snapshot_consistency
            assert sc3.mode == "no_database_reads"
            assert sc3.is_atomic_snapshot is False
            assert sc3.distinct_read_transactions == 0
            assert sc3.warning == NO_DATABASE_READS_WARNING
            assert NO_DATABASE_READS_WARNING in scan_only_with.metadata.known_limitations
            assert len(scan_only_with.metadata.sections) == 1
            assert scan_only_with.metadata.sections[0].section_read_sequence == 1

            # 4. Scan-only report WITHOUT scan file: 0 SQLite reads -> no_database_reads.
            scan_only_without = build_analyst_report_bundle(
                da,
                "pf-prov",
                sections=("risk_scan_rejected",),
                scan_file=None,
                now=T4,
            )
            sc4 = scan_only_without.metadata.snapshot_consistency
            assert sc4.mode == "no_database_reads"
            assert sc4.is_atomic_snapshot is False
            assert sc4.distinct_read_transactions == 0
            assert sc4.warning == NO_DATABASE_READS_WARNING
            assert NO_DATABASE_READS_WARNING in scan_only_without.metadata.known_limitations
            assert len(scan_only_without.metadata.sections) == 1
            assert scan_only_without.metadata.sections[0].available is False
            assert scan_only_without.metadata.sections[0].section_read_sequence is None
    finally:
        writer.close()
