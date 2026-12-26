"""Tests for Milestone 10.5c deterministic ResearchRenderer and end-to-end workflow."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.analytics import (
    OperationalProvenance,
    ResearchAnalyticsService,
    ResearchRenderer,
    TradeOutcome,
    render_research_json,
    render_research_markdown,
)
from app.backtesting.models import (
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    EquityPoint,
    FeeConversionRecord,
)
from app.replay.config import SyncConfig
from app.replay.engine import ReplayRunResult
from app.risk.policy import RiskPolicy
from app.trading.config import PaperTradingConfig
from app.validation.models import TimeWindow, ValidationReport, WalkForwardWindow, WindowEvaluation

UTC = timezone.utc


def _ts(offset_s: int = 0) -> datetime:
    return datetime(2026, 4, 1, 0, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_s)


def _build_full_fixtures() -> tuple[BacktestResult, ValidationReport, list[TradeOutcome]]:
    cfg = BacktestConfig(
        dataset_id="ds-e2e-001",
        dataset_manifest_sha256="c" * 64,
        strategy_kind="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        start_utc=_ts(0),
        end_utc=_ts(300),
        initial_balances={
            "binance": {"USDT": Decimal("5000")},
            "kraken": {"USDT": Decimal("5000")},
        },
        trade_quote_amount=Decimal("1000"),
        min_profit_percent=Decimal("0.30"),
        quote_currency="USDT",
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=2000),
        risk_policy=RiskPolicy(
            max_trade_notional=Decimal("2000"),
            max_open_exposure=Decimal("10000"),
            max_daily_loss=Decimal("500"),
            min_net_profit=Decimal("1"),
            min_net_return_percent=Decimal("0.05"),
            currency="USDT",
        ),
        paper_config=PaperTradingConfig(),
    )
    rr = ReplayRunResult(
        status="completed",
        replay_spec_id="spec-e2e-001",
        run_id="run-e2e-001",
        events_processed=50,
        executions_attempted=10,
        executions_persisted=8,
        executions_rejected=2,
        ambiguity_count=0,
        late_dropped_events=0,
        dropped_unsynced_deltas=0,
        financial_output_digest="d" * 64,
        db_path=Path("/tmp/e2e/replay.db"),
    )
    high_prec_pnl = Decimal("123." + "0" * 30 + "1")
    metrics = BacktestMetrics(
        currency="USDT",
        initial_equity=Decimal("10000"),
        final_equity=Decimal("10000") + high_prec_pnl,
        gross_pnl=high_prec_pnl + Decimal("15"),
        total_fees=Decimal("15"),
        net_pnl=high_prec_pnl,
        realized_pnl=Decimal("100"),
        unrealized_pnl=high_prec_pnl - Decimal("100"),
        net_return_percent=Decimal("1.23"),
        max_drawdown=Decimal("40"),
        max_drawdown_percent=Decimal("0.4"),
        trade_count=8,
        winning_trades=0,
        losing_trades=0,
        rejected_opportunities=2,
    )
    curve = (
        EquityPoint(timestamp_utc=_ts(0), equity=Decimal("10000"), drawdown=Decimal("0"), drawdown_percent=Decimal("0"), realized_pnl=Decimal("0")),
        EquityPoint(timestamp_utc=_ts(60), equity=Decimal("10080"), drawdown=Decimal("0"), drawdown_percent=Decimal("0"), realized_pnl=Decimal("50")),
        EquityPoint(timestamp_utc=_ts(120), equity=Decimal("10040"), drawdown=Decimal("40"), drawdown_percent=Decimal("0.396"), realized_pnl=Decimal("50")),
        EquityPoint(timestamp_utc=_ts(180), equity=Decimal("10000") + high_prec_pnl, drawdown=Decimal("0"), drawdown_percent=Decimal("0"), realized_pnl=Decimal("100")),
    )
    fee_records = (
        FeeConversionRecord(
            execution_id="exec-1",
            fill_id="fill-1",
            exchange_id="binance",
            fee_currency="USDT",
            fee_amount=Decimal("15"),
            conversion_pair=None,
            conversion_price=Decimal("1"),
            fee_in_quote=Decimal("15"),
            source="quote_currency",
            timestamp_utc=_ts(60),
        ),
    )
    bt = BacktestResult(
        config=cfg,
        replay_result=rr,
        metrics=metrics,
        equity_curve=curve,
        executions_count=8,
        financial_output_digest="d" * 64,
        fee_conversion_records=fee_records,
        fee_conversion_record_count=1,
    )

    def _win(idx: int, train_s: tuple[int, int], test_s: tuple[int, int], is_init: str, is_ret: str, oos_ret: str, oos_trades: int) -> WindowEvaluation:
        w = WalkForwardWindow(
            index=idx,
            train=TimeWindow(start_utc=_ts(train_s[0]), end_utc=_ts(train_s[1])),
            test=TimeWindow(start_utc=_ts(test_s[0]), end_utc=_ts(test_s[1])),
            purge_gap_seconds=0,
        )
        m_is = metrics.model_copy(
            update={"initial_equity": Decimal(is_init), "net_return_percent": Decimal(is_ret)}
        )
        m_oos = metrics.model_copy(
            update={"net_return_percent": Decimal(oos_ret), "trade_count": oos_trades}
        )
        return WindowEvaluation(
            window=w,
            selected_params={"min_profit_percent": Decimal("0.30")},
            in_sample_metrics=m_is,
            out_of_sample_metrics=m_oos,
            return_degradation_percent=Decimal(is_ret) - Decimal(oos_ret),
        )

    vr = ValidationReport(
        mode="anchored",
        windows=(
            _win(0, (0, 3600), (3600, 5400), "10000", "2", "1", 12),
            _win(1, (0, 7200), (7200, 9000), "10000", "3", "2", 12),
            _win(2, (0, 10800), (10800, 12600), "10000", "4", "1", 12),
            _win(3, (0, 14400), (14400, 16200), "0", "0", "5", 0),  # excluded window
        ),
        aggregate_oos_net_pnl=Decimal("300"),
        aggregate_oos_trades=36,
        test_period_isolated=True,
        sufficient_sample=False,
        limitations=("SHORT_CALENDAR_SPAN",),
    )
    trades = [
        TradeOutcome(trade_id="t1", symbol="BTC/USDT", quote_currency="USDT", net_pnl=Decimal("80"), attribution_method="explicit"),
        TradeOutcome(trade_id="t2", symbol="BTC/USDT", quote_currency="USDT", net_pnl=Decimal("-20"), attribution_method="explicit"),
    ]
    return bt, vr, trades


def test_end_to_end_json_and_markdown_rendering_and_digest_preservation() -> None:
    bt, vr, trades = _build_full_fixtures()
    svc = ResearchAnalyticsService()
    prov = OperationalProvenance(
        generated_at_utc=_ts(500),
        distinct_read_transactions=0,
        source_db_path="/tmp/e2e/replay.db",
    )
    expected_map = {"exec-1": (Decimal("22.5"), "USDT"), "exec|2": (Decimal("5"), "USDC")}
    report = svc.build_report(
        backtest_result=bt,
        validation_report=vr,
        completed_trades=trades,
        expected_profit_by_execution=expected_map,
        cumulative_executed_notional=Decimal("15000"),
        balances_by_venue={("binance", "USDT"): Decimal("5000")},
        valuation_timestamp_utc=_ts(180),
        provenance=prov,
    )
    expected_sha = report.report_sha256

    renderer = ResearchRenderer()
    json_out_1 = renderer.render_json(report)
    json_out_2 = render_research_json(report)
    assert json_out_1 == json_out_2

    parsed = json.loads(json_out_1)
    assert parsed["report_sha256"] == expected_sha
    # Exact >28-digit Decimal preserved as string, never converted through float
    expected_high_prec = "123." + "0" * 30 + "1"
    assert parsed["payload"]["performance_summary"]["net_pnl_mark_to_market"]["value"] == expected_high_prec
    assert isinstance(parsed["payload"]["performance_summary"]["net_pnl_mark_to_market"]["value"], str)
    assert parsed["payload"]["execution_summary"]["slippage"]["value"] is None
    assert parsed["payload"]["execution_summary"]["slippage"]["status"] == "unavailable"
    assert parsed["payload"]["robustness_summary"]["excluded_window_count"] == 1
    assert parsed["payload"]["robustness_summary"]["sufficient_sample"] is False

    md_1 = renderer.render_markdown(report)
    md_2 = render_research_markdown(report)
    assert md_1 == md_2

    # All 12 required sections present
    for section in (
        "## 1. Research Report Identity and Provenance",
        "## 2. Dataset and Backtest Configuration Summary",
        "## 3. Overall Performance Metrics",
        "## 4. Drawdown and Equity Analysis",
        "## 5. Execution and Profitability Breakdown",
        "## 6. Completed-Trade Statistics",
        "## 7. Inventory and Capital Exposure",
        "## 8. Risk-Adjusted Performance Ratios and Sampling Assumptions",
        "## 9. Walk-Forward Robustness and Excluded Windows",
        "## 10. Unavailable Metrics and Explicit Limitations",
        "## 11. Data Availability Matrix",
        "## 12. Canonical Report Digest",
    ):
        assert section in md_1

    # Key safety / semantic guarantees
    assert expected_sha in md_1
    assert expected_high_prec in md_1
    assert "INCOMPARABLE_ACCOUNTING_BASIS" in md_1
    assert "DECISION_PRICE_UNAVAILABLE" in md_1
    assert "SOURCE_VALIDATION_INSUFFICIENT_SAMPLE" in md_1
    assert "SHORT_CALENDAR_SPAN" in md_1
    assert "ANCHORED_DURATION_GROWTH" in md_1
    assert "exec\\|2" in md_1  # Markdown pipe escaped
    # Excluded window 3 is explicitly shown in per-window breakdown
    assert "| 3 | Unavailable | 5 | Unavailable | unavailable |" in md_1
    # Source report digest and expected map remain unmutated
    assert report.report_sha256 == expected_sha
    assert expected_map["exec-1"] == (Decimal("22.5"), "USDT")


def test_provenance_changes_json_metadata_only_not_canonical_digest() -> None:
    bt, vr, _ = _build_full_fixtures()
    svc = ResearchAnalyticsService()
    r1 = svc.build_report(
        backtest_result=bt,
        validation_report=vr,
        provenance=OperationalProvenance(generated_at_utc=_ts(1), source_db_path="/host-a/db"),
    )
    r2 = svc.build_report(
        backtest_result=bt,
        validation_report=vr,
        provenance=OperationalProvenance(generated_at_utc=_ts(9999), source_db_path="/host-b/db"),
    )
    j1 = json.loads(render_research_json(r1))
    j2 = json.loads(render_research_json(r2))
    assert j1["report_sha256"] == j2["report_sha256"]
    assert j1["payload"] == j2["payload"]
    assert j1["provenance"]["source_db_path"] != j2["provenance"]["source_db_path"]


def test_partial_report_and_invalid_renderer_inputs() -> None:
    bt, _, _ = _build_full_fixtures()
    minimal_bt = bt.model_copy(update={"equity_curve": ()})
    report = ResearchAnalyticsService().build_report(
        backtest_result=minimal_bt,
        provenance=OperationalProvenance(generated_at_utc=_ts(0)),
    )
    md = render_research_markdown(report)
    assert "COMPLETED_TRADE_ATTRIBUTION_UNAVAILABLE" in md
    assert "no `ValidationReport` supplied" in md
    assert "insufficient equity curve observations" in md
    assert "TIME_RESOLVED_EXPOSURE_UNAVAILABLE" in md

    renderer = ResearchRenderer()
    with pytest.raises(TypeError):
        renderer.render_json("not-a-report")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        renderer.render_markdown({})  # type: ignore[arg-type]


def test_markdown_escaping_neutralizes_links_images_and_table_injection() -> None:
    from app.analytics.research_models import AnnotatedMetric, ResearchReport

    bt, vr, _ = _build_full_fixtures()
    svc = ResearchAnalyticsService()
    link_payload = "[click](https://evil.example)"
    img_payload = "![tracker](https://evil.example/px.png)"
    html_payload = "<img src=x onerror=alert(1)>"
    pipe_nl_payload = "a|b\nc\r\nd"
    ref_link_payload = "[reflink][r1]"

    base_report = svc.build_report(
        backtest_result=bt,
        validation_report=vr,
        provenance=OperationalProvenance(
            generated_at_utc=_ts(10),
            source_db_path=f"/tmp/{link_payload}/replay.db",
            engine_version=f"1.0 {img_payload} {pipe_nl_payload}",
        ),
    )

    # Construct a valid report with adversarial strings in metric warning, source_refs,
    # report warnings, and breakdown keys/values.
    bad_metric = AnnotatedMetric(
        value=Decimal("10"),
        status="available",
        unit="USDT",
        formula_id="net_pnl_mark_to_market",
        source_refs=(f"src:{link_payload}", f"img:{img_payload}"),
        warning=f"warn {ref_link_payload} {html_payload} {pipe_nl_payload}",
    )
    new_perf = base_report.payload.performance_summary.model_copy(
        update={"net_pnl_mark_to_market": bad_metric}
    )
    new_breakdowns = {
        **dict(base_report.payload.breakdowns),
        "expected_profit_by_execution": {
            f"exec-{link_payload}": {
                "evaluated_net_profit": Decimal("5"),
                "currency": "USDT",
                "basis": f"basis-{img_payload}",
            }
        },
        "native_balances_by_venue": {
            f"binance:{img_payload}": Decimal("100"),
        },
    }
    new_payload = base_report.payload.model_copy(
        update={
            "performance_summary": new_perf,
            "breakdowns": new_breakdowns,
            "warnings": (
                f"REPORT_WARN {link_payload}",
                f"# ForgedHeading {img_payload} {pipe_nl_payload}",
            ),
        }
    )
    report = ResearchReport.build(payload=new_payload, provenance=base_report.provenance)
    md = render_research_markdown(report)

    # None of the raw active Markdown / HTML constructs appear unescaped
    for forbidden in (
        link_payload,
        img_payload,
        html_payload,
        ref_link_payload,
        "a|b\nc",
        "\n# ForgedHeading",
        "- # ForgedHeading",
    ):
        assert forbidden not in md

    # Escaped literal representations ARE present and readable
    assert "\\[click\\]\\(https\\://evil.example\\)" in md
    assert "\\!\\[tracker\\]\\(https\\://evil.example/px.png\\)" in md
    assert "\\[reflink\\]\\[r1\\]" in md
    assert "&lt;img src=x onerror=alert\\(1\\)&gt;" in md
    assert "a\\|b c d" in md
    assert "\\# ForgedHeading" in md
    # Ordinary readable identifiers remain untouched
    assert "REPORT_WARN" in md
    assert "net_pnl_mark_to_market" in md
    assert report.report_sha256 in md
    # JSON output preserves exact raw values and digest (escaping is Markdown-only)
    parsed = json.loads(render_research_json(report))
    assert parsed["report_sha256"] == report.report_sha256
    assert link_payload in parsed["payload"]["performance_summary"]["net_pnl_mark_to_market"]["source_refs"][0]


def test_markdown_escaping_neutralizes_bare_autolinks() -> None:
    from app.analytics.research_models import AnnotatedMetric, ResearchReport

    bt, vr, _ = _build_full_fixtures()
    svc = ResearchAnalyticsService()
    bare_https = "https://evil.example/path"
    bare_http = "http://evil.example"
    bare_www = "www.evil.example"
    bare_www_upper = "WWW.EVIL.EXAMPLE"

    base_report = svc.build_report(
        backtest_result=bt,
        validation_report=vr,
        provenance=OperationalProvenance(
            generated_at_utc=_ts(10),
            source_db_path=f"/tmp/{bare_https}",
            engine_version=f"{bare_http} {bare_www}",
        ),
    )
    bad_metric = AnnotatedMetric(
        value=Decimal("10"),
        status="available",
        unit="USDT",
        formula_id="net_pnl_mark_to_market",
        source_refs=(f"src:{bare_https}", f"ref:{bare_www}"),
        warning=f"see {bare_http} and {bare_www_upper}",
    )
    new_perf = base_report.payload.performance_summary.model_copy(
        update={"net_pnl_mark_to_market": bad_metric}
    )
    new_breakdowns = {
        **dict(base_report.payload.breakdowns),
        "expected_profit_by_execution": {
            f"exec-{bare_www}": {
                "evaluated_net_profit": Decimal("5"),
                "currency": "USDT",
                "basis": f"origin {bare_https}",
            }
        },
        "native_balances_by_venue": {
            f"binance:{bare_http}": Decimal("100"),
        },
    }
    new_payload = base_report.payload.model_copy(
        update={
            "performance_summary": new_perf,
            "breakdowns": new_breakdowns,
            "warnings": (
                f"WARN_URL {bare_https} {bare_http} {bare_www}",
            ),
        }
    )
    report = ResearchReport.build(payload=new_payload, provenance=base_report.provenance)
    md = render_research_markdown(report)

    # No active bare autolink sequences anywhere in Markdown output
    for forbidden in ("https://", "http://", "www.evil.example", "WWW.EVIL.EXAMPLE"):
        assert forbidden not in md

    # Escaped readable forms remain present
    assert "https\\://evil.example/path" in md
    assert "http\\://evil.example" in md
    assert "www\\.evil.example" in md
    assert "WWW\\.EVIL.EXAMPLE" in md
    assert "WARN_URL" in md
    assert "net_pnl_mark_to_market" in md
    assert report.report_sha256 in md

    # JSON output retains original unmodified values and digest
    parsed = json.loads(render_research_json(report))
    assert parsed["report_sha256"] == report.report_sha256
    assert parsed["provenance"]["source_db_path"] == f"/tmp/{bare_https}"
    assert parsed["payload"]["performance_summary"]["net_pnl_mark_to_market"]["warning"] == (
        f"see {bare_http} and {bare_www_upper}"
    )
    assert f"src:{bare_https}" in parsed["payload"]["performance_summary"]["net_pnl_mark_to_market"]["source_refs"]
    assert parsed["payload"]["warnings"] == [f"WARN_URL {bare_https} {bare_http} {bare_www}"]
