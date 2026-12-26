"""Comprehensive offline tests for Milestone 7.1 execution performance analytics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from app.analytics import (
    AnalyticsService,
    DurationStatistics,
    ExecutionPerformanceReport,
    FillRatioDistribution,
    PortfolioNotFoundError,
    compute_average_decimal,
    compute_duration_statistics,
    compute_fill_ratio_distribution,
    compute_nearest_rank_percentile,
    compute_rate,
)
from app.database.connection import DatabaseConnection
from app.database.migrations import run_migrations

BASE_TS = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _setup_db(tmp_path: Path, portfolio_id: str = "pf-perf") -> tuple[DatabaseConnection, Path]:
    db_path = tmp_path / "analytics_perf.db"
    db = DatabaseConnection(str(db_path))
    run_migrations(db)
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO portfolios (portfolio_id, created_at, updated_at, entry_seq)
            VALUES (?, ?, ?, ?)
            """,
            (portfolio_id, BASE_TS.isoformat(), BASE_TS.isoformat(), 0),
        )
    return db, db_path


def _insert_execution(
    db: DatabaseConnection,
    *,
    portfolio_id: str = "pf-perf",
    execution_id: str,
    opportunity_id: str = "opp-1",
    status: str = "completed",
    outcome: str = "completed",
    has_residual_exposure: bool = False,
    started_at: datetime = BASE_TS,
    completed_at: datetime | None = None,
) -> None:
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO executions (
                portfolio_id, execution_id, opportunity_id, status, outcome,
                has_residual_exposure, started_at, completed_at,
                failure_reasons_json, risk_assessment_json, payload_digest, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                portfolio_id,
                execution_id,
                opportunity_id,
                status,
                outcome,
                1 if has_residual_exposure else 0,
                started_at.isoformat(),
                completed_at.isoformat() if completed_at is not None else None,
                "[]",
                "{}",
                f"digest-{execution_id}",
                started_at.isoformat(),
            ),
        )


def _insert_order(
    db: DatabaseConnection,
    *,
    portfolio_id: str = "pf-perf",
    order_id: str,
    execution_id: str,
    opportunity_id: str = "opp-1",
    exchange_id: str = "binance",
    symbol: str = "BTC/USDT",
    side: str = "buy",
    requested_quantity: str = "1",
    status: str = "filled",
    created_at: datetime = BASE_TS,
) -> None:
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, portfolio_id, execution_id, opportunity_id,
                exchange_id, symbol, side, order_type, requested_quantity,
                status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                portfolio_id,
                execution_id,
                opportunity_id,
                exchange_id,
                symbol,
                side,
                "market",
                requested_quantity,
                status,
                created_at.isoformat(),
                created_at.isoformat(),
            ),
        )


def _insert_fill(
    db: DatabaseConnection,
    *,
    portfolio_id: str = "pf-perf",
    fill_id: str,
    order_id: str,
    execution_id: str,
    exchange_id: str = "binance",
    symbol: str = "BTC/USDT",
    side: str = "buy",
    filled_quantity: str = "1",
    fill_price: str = "60000",
    fee_amount: str = "0.001",
    fee_currency: str = "BTC",
    filled_at: datetime = BASE_TS,
) -> None:
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO fills (
                portfolio_id, fill_id, order_id, execution_id,
                exchange_id, symbol, side, filled_quantity,
                fill_price, fee_amount, fee_currency, filled_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                portfolio_id,
                fill_id,
                order_id,
                execution_id,
                exchange_id,
                symbol,
                side,
                filled_quantity,
                fill_price,
                fee_amount,
                fee_currency,
                filled_at.isoformat(),
            ),
        )


# ---------------------------------------------------------------------------
# Unit tests for Milestone 7.1 metric helpers
# ---------------------------------------------------------------------------


def test_compute_rate_basic_and_zero_denominator() -> None:
    assert compute_rate(0, 0) is None
    assert compute_rate(3, 0) is None
    assert compute_rate(1, -2) is None
    assert compute_rate(1, 4) == Decimal("0.25")
    assert compute_rate(0, 5) == Decimal("0")
    assert compute_rate(5, 5) == Decimal("1")


def test_compute_average_decimal() -> None:
    assert compute_average_decimal([]) is None
    assert compute_average_decimal([Decimal("2")]) == Decimal("2")
    assert compute_average_decimal([Decimal("1"), Decimal("2"), Decimal("3")]) == Decimal("2")


def test_compute_nearest_rank_percentile() -> None:
    assert compute_nearest_rank_percentile([], 90) is None
    assert compute_nearest_rank_percentile([Decimal("5")], 90) is None
    vals = [Decimal(i) for i in range(1, 11)]
    assert compute_nearest_rank_percentile(vals, 90) == Decimal("9")
    assert compute_nearest_rank_percentile(vals, 95) == Decimal("10")


def test_compute_duration_statistics_excludes_missing_and_negative() -> None:
    empty = compute_duration_statistics([None, None, Decimal("-1")])
    assert empty == DurationStatistics(observation_count=0, excluded_count=3)

    single = compute_duration_statistics([Decimal("4"), None])
    assert single.observation_count == 1
    assert single.excluded_count == 1
    assert single.average_seconds == Decimal("4")
    assert single.median_seconds == Decimal("4")
    assert single.min_seconds == Decimal("4")
    assert single.max_seconds == Decimal("4")
    assert single.p90_seconds is None
    assert single.p95_seconds is None

    even = compute_duration_statistics([Decimal("10"), Decimal("2"), Decimal("4"), Decimal("8"), None])
    assert even.observation_count == 4
    assert even.excluded_count == 1
    assert even.average_seconds == Decimal("6")
    assert even.median_seconds == Decimal("6")
    assert even.min_seconds == Decimal("2")
    assert even.max_seconds == Decimal("10")
    assert even.p90_seconds == Decimal("10")
    assert even.p95_seconds == Decimal("10")


def test_compute_fill_ratio_distribution_buckets() -> None:
    dist = compute_fill_ratio_distribution(
        [
            Decimal("0"),
            Decimal("0.10"),
            Decimal("0.25"),
            Decimal("0.50"),
            Decimal("0.75"),
            Decimal("0.99"),
            Decimal("1"),
            None,
            Decimal("-0.1"),
            Decimal("1.2"),
            Decimal("NaN"),
        ]
    )
    assert dist == FillRatioDistribution(
        zero=1,
        gt_0_to_25=2,
        gt_25_to_50=1,
        gt_50_to_75=1,
        gt_75_lt_100=1,
        full_100=1,
        invalid_or_unavailable=4,
    )


# ---------------------------------------------------------------------------
# Service integration tests
# ---------------------------------------------------------------------------


def test_empty_and_missing_portfolio(tmp_path: Path) -> None:
    db, _ = _setup_db(tmp_path)
    service = AnalyticsService(db)

    with pytest.raises(PortfolioNotFoundError):
        service.get_execution_performance_report("does-not-exist")

    report = service.get_execution_performance_report("pf-perf")
    assert isinstance(report, ExecutionPerformanceReport)
    assert report.rates.total_executions == 0
    assert report.rates.completion_rate is None
    assert report.rates.partial_execution_rate is None
    assert report.rates.failure_rate is None
    assert report.rates.cancellation_rate is None
    assert report.rates.residual_exposure_rate is None
    assert report.rates.terminal_completion_rate is None
    assert report.duration_statistics == DurationStatistics(observation_count=0, excluded_count=0)
    assert report.total_orders == 0
    assert report.total_fills == 0
    assert report.average_fill_ratio is None
    assert report.multi_leg_quality == ()
    assert report.by_exchange == ()
    assert report.by_symbol == ()
    assert report.by_side == ()


def test_all_completed_and_all_failed(tmp_path: Path) -> None:
    db_c, _ = _setup_db(tmp_path / "completed", "pf-c")
    for i in range(2):
        eid = f"exec-c-{i}"
        _insert_execution(
            db_c,
            portfolio_id="pf-c",
            execution_id=eid,
            status="completed",
            outcome="completed",
            started_at=BASE_TS + timedelta(seconds=i * 10),
            completed_at=BASE_TS + timedelta(seconds=i * 10 + 5),
        )
    rep_c = AnalyticsService(db_c).get_execution_performance_report("pf-c")
    assert rep_c.rates.completion_rate == Decimal("1")
    assert rep_c.rates.terminal_completion_rate == Decimal("1")
    assert rep_c.rates.failure_rate == Decimal("0")

    db_f, _ = _setup_db(tmp_path / "failed", "pf-f")
    _insert_execution(
        db_f,
        portfolio_id="pf-f",
        execution_id="exec-f-1",
        status="failed",
        outcome="failed_no_fills",
        started_at=BASE_TS,
        completed_at=BASE_TS + timedelta(seconds=2),
    )
    rep_f = AnalyticsService(db_f).get_execution_performance_report("pf-f")
    assert rep_f.rates.failure_rate == Decimal("1")
    assert rep_f.rates.completion_rate == Decimal("0")
    assert rep_f.rates.terminal_completion_rate == Decimal("0")


def test_mixed_statuses_explicit_denominators_and_durations(tmp_path: Path) -> None:
    db, _ = _setup_db(tmp_path)
    # 1 completed (2s), 1 completed (6s), 1 partially_executed (no completed_at, residual exposure),
    # 1 failed (4s), 1 cancelled (8s), 1 pending (no completed_at)
    # total = 6, terminal = completed(2) + failed(1) + cancelled(1) = 4
    _insert_execution(
        db,
        execution_id="e1",
        status="completed",
        outcome="completed",
        started_at=BASE_TS,
        completed_at=BASE_TS + timedelta(seconds=2),
    )
    _insert_execution(
        db,
        execution_id="e2",
        status="completed",
        outcome="completed",
        started_at=BASE_TS + timedelta(seconds=10),
        completed_at=BASE_TS + timedelta(seconds=16),
    )
    _insert_execution(
        db,
        execution_id="e3",
        status="partially_executed",
        outcome="partial_with_exposure",
        has_residual_exposure=True,
        started_at=BASE_TS + timedelta(seconds=20),
        completed_at=None,
    )
    _insert_execution(
        db,
        execution_id="e4",
        status="failed",
        outcome="failed_no_fills",
        started_at=BASE_TS + timedelta(seconds=30),
        completed_at=BASE_TS + timedelta(seconds=34),
    )
    _insert_execution(
        db,
        execution_id="e5",
        status="cancelled",
        outcome="cancelled",
        started_at=BASE_TS + timedelta(seconds=40),
        completed_at=BASE_TS + timedelta(seconds=48),
    )
    _insert_execution(
        db,
        execution_id="e6",
        status="pending",
        outcome="pending",
        started_at=BASE_TS + timedelta(seconds=50),
        completed_at=None,
    )

    rep = AnalyticsService(db).get_execution_performance_report("pf-perf")
    r = rep.rates
    assert r.total_executions == 6
    assert r.terminal_executions == 4
    assert r.pending_executions == 1
    assert r.completed_executions == 2
    assert r.partially_executed_executions == 1
    assert r.failed_executions == 1
    assert r.cancelled_executions == 1
    assert r.executions_with_residual_exposure == 1
    assert r.completion_rate == Decimal("2") / Decimal("6")
    assert r.partial_execution_rate == Decimal("1") / Decimal("6")
    assert r.failure_rate == Decimal("1") / Decimal("6")
    assert r.cancellation_rate == Decimal("1") / Decimal("6")
    assert r.residual_exposure_rate == Decimal("1") / Decimal("6")
    # terminal_completion_rate excludes pending and partially_executed
    assert r.terminal_completion_rate == Decimal("0.5")

    ds = rep.duration_statistics
    assert ds.observation_count == 4
    assert ds.excluded_count == 2
    assert ds.min_seconds == Decimal("2")
    assert ds.max_seconds == Decimal("8")
    assert ds.average_seconds == Decimal("5")
    assert ds.median_seconds == Decimal("5")
    assert ds.p90_seconds == Decimal("8")
    assert ds.p95_seconds == Decimal("8")

    assert dict(rep.by_status) == {
        "completed": 2,
        "partially_executed": 1,
        "failed": 1,
        "cancelled": 1,
        "pending": 1,
    }
    assert dict(rep.by_outcome) == {
        "completed": 2,
        "partial_with_exposure": 1,
        "failed_no_fills": 1,
        "cancelled": 1,
        "pending": 1,
    }


def test_multileg_quality_breakdowns_and_zero_quantity(tmp_path: Path) -> None:
    db, _ = _setup_db(tmp_path)

    # Execution A: mixed legs (one fully filled BTC/USDT buy on binance, one unfilled ETH/USDT sell on kraken)
    _insert_execution(db, execution_id="exec-mixed", status="partially_executed", outcome="partial_with_exposure", has_residual_exposure=True)
    _insert_order(db, order_id="ord-a1", execution_id="exec-mixed", exchange_id="binance", symbol="BTC/USDT", side="buy", requested_quantity="0.5", status="filled")
    _insert_fill(db, fill_id="fill-a1", order_id="ord-a1", execution_id="exec-mixed", exchange_id="binance", symbol="BTC/USDT", side="buy", filled_quantity="0.5")
    _insert_order(db, order_id="ord-a2", execution_id="exec-mixed", exchange_id="kraken", symbol="ETH/USDT", side="sell", requested_quantity="2.0", status="rejected")

    # Execution B: both legs partially filled with different ratios (0.25 vs 0.60)
    _insert_execution(db, execution_id="exec-partial", status="partially_executed", outcome="partial_with_exposure", has_residual_exposure=True, started_at=BASE_TS + timedelta(seconds=5))
    _insert_order(db, order_id="ord-b1", execution_id="exec-partial", exchange_id="binance", symbol="BTC/USDT", side="buy", requested_quantity="1.0", status="partially_filled")
    _insert_fill(db, fill_id="fill-b1", order_id="ord-b1", execution_id="exec-partial", exchange_id="binance", symbol="BTC/USDT", side="buy", filled_quantity="0.25")
    _insert_order(db, order_id="ord-b2", execution_id="exec-partial", exchange_id="kraken", symbol="BTC/USDT", side="sell", requested_quantity="1.0", status="partially_filled")
    _insert_fill(db, fill_id="fill-b2", order_id="ord-b2", execution_id="exec-partial", exchange_id="kraken", symbol="BTC/USDT", side="sell", filled_quantity="0.60")

    # Execution C: no orders
    _insert_execution(db, execution_id="exec-empty", status="failed", outcome="failed_no_fills", started_at=BASE_TS + timedelta(seconds=10), completed_at=BASE_TS + timedelta(seconds=11))

    # Execution D: invalid zero requested quantity order (no fabricated fill_ratio)
    _insert_execution(db, execution_id="exec-zero", status="failed", outcome="failed_no_fills", started_at=BASE_TS + timedelta(seconds=15), completed_at=BASE_TS + timedelta(seconds=16))
    _insert_order(db, order_id="ord-z1", execution_id="exec-zero", exchange_id="binance", symbol="ETH/USDT", side="buy", requested_quantity="0", status="rejected")

    rep = AnalyticsService(db).get_execution_performance_report("pf-perf")

    assert rep.total_orders == 5
    assert rep.total_fills == 3
    assert rep.fully_filled_orders == 1
    assert rep.partially_filled_orders == 2
    assert rep.unfilled_orders == 2
    # Valid ratios: 1.0, 0.0, 0.25, 0.60 -> avg = 1.85 / 4 = 0.4625
    assert rep.average_fill_ratio == Decimal("0.4625")
    assert rep.fill_ratio_distribution == FillRatioDistribution(
        zero=1,
        gt_0_to_25=1,
        gt_25_to_50=0,
        gt_50_to_75=1,
        gt_75_lt_100=0,
        full_100=1,
        invalid_or_unavailable=1,
    )

    ml_by_id = {m.execution_id: m for m in rep.multi_leg_quality}

    mixed = ml_by_id["exec-mixed"]
    assert mixed.legs_available is True
    assert mixed.leg_count == 2
    assert mixed.filled_leg_count == 1
    assert mixed.unfilled_leg_count == 1
    assert mixed.all_legs_filled is False
    assert mixed.has_mixed_leg_fills is True
    assert mixed.least_filled_leg is not None
    assert mixed.least_filled_leg.order_id == "ord-a2"
    assert mixed.least_filled_leg.fill_ratio == Decimal("0")

    part = ml_by_id["exec-partial"]
    assert part.legs_available is True
    assert part.partially_filled_leg_count == 2
    assert part.all_legs_filled is False
    assert part.has_mixed_leg_fills is False
    assert part.least_filled_leg is not None
    assert part.least_filled_leg.order_id == "ord-b1"
    assert part.least_filled_leg.fill_ratio == Decimal("0.25")

    empty_leg = ml_by_id["exec-empty"]
    assert empty_leg.legs_available is False
    assert empty_leg.leg_count == 0
    assert empty_leg.all_legs_filled is None
    assert empty_leg.has_mixed_leg_fills is None
    assert empty_leg.least_filled_leg is None

    # Breakdowns keep symbols separated and never add BTC + ETH quantities
    ex_map = {e.exchange_id: e for e in rep.by_exchange}
    assert set(ex_map.keys()) == {"binance", "kraken"}
    assert ex_map["binance"].order_count == 3
    assert ex_map["kraken"].order_count == 2
    assert not hasattr(ex_map["binance"], "requested_quantity")

    sym_map = {s.symbol: s for s in rep.by_symbol}
    assert sym_map["BTC/USDT"].requested_quantity == Decimal("2.5")
    assert sym_map["BTC/USDT"].filled_quantity == Decimal("1.35")
    assert sym_map["BTC/USDT"].unfilled_quantity == Decimal("1.15")
    assert sym_map["ETH/USDT"].requested_quantity == Decimal("2.0")
    assert sym_map["ETH/USDT"].filled_quantity == Decimal("0")

    side_map = {s.side: s for s in rep.by_side}
    assert side_map["buy"].order_count == 3
    assert side_map["sell"].order_count == 2


def test_time_window_immutability_and_read_only_db(tmp_path: Path) -> None:
    db, db_path = _setup_db(tmp_path)
    _insert_execution(db, execution_id="early", status="completed", outcome="completed", started_at=BASE_TS, completed_at=BASE_TS + timedelta(seconds=1))
    _insert_order(db, order_id="o-early", execution_id="early", requested_quantity="1")
    _insert_fill(db, fill_id="f-early", order_id="o-early", execution_id="early", filled_quantity="1")

    _insert_execution(db, execution_id="mid", status="failed", outcome="failed_no_fills", started_at=BASE_TS + timedelta(hours=1), completed_at=BASE_TS + timedelta(hours=1, seconds=3))
    _insert_execution(db, execution_id="late", status="completed", outcome="completed", started_at=BASE_TS + timedelta(hours=2), completed_at=BASE_TS + timedelta(hours=2, seconds=4))

    before_bytes = db_path.read_bytes()

    # Non-UTC offset representing BASE_TS + 30 min to BASE_TS + 90 min
    ist = timezone(timedelta(hours=5, minutes=30))
    since_ist = (BASE_TS + timedelta(minutes=30)).astimezone(ist)
    until_ist = (BASE_TS + timedelta(minutes=90)).astimezone(ist)

    rep = AnalyticsService(db).get_execution_performance_report("pf-perf", since=since_ist, until=until_ist)
    assert rep.period_start == BASE_TS + timedelta(minutes=30)
    assert rep.period_end == BASE_TS + timedelta(minutes=90)
    assert rep.rates.total_executions == 1
    assert rep.rates.failed_executions == 1
    assert rep.total_orders == 0
    assert rep.total_fills == 0

    # Deep immutability checks
    assert isinstance(rep.by_status, MappingProxyType)
    assert isinstance(rep.by_outcome, MappingProxyType)
    with pytest.raises(TypeError):
        rep.by_status["failed"] = 99  # type: ignore[index]
    with pytest.raises(TypeError):
        rep.by_outcome["failed_no_fills"] = 99  # type: ignore[index]
    with pytest.raises(ValidationError):
        rep.total_orders = 123  # type: ignore[misc]

    # Database bytes unchanged (strictly read-only)
    assert db_path.read_bytes() == before_bytes


def test_multileg_has_mixed_leg_fills_classification_matrix(tmp_path: Path) -> None:
    """Milestone 7.1.1 regression matrix for all 8 has_mixed_leg_fills cases."""
    db, _ = _setup_db(tmp_path)

    # 1. One partially filled leg -> False
    _insert_execution(db, execution_id="case-1-single-partial", status="partially_executed", outcome="partial_with_exposure", has_residual_exposure=True, started_at=BASE_TS)
    _insert_order(db, order_id="c1-o1", execution_id="case-1-single-partial", requested_quantity="1.0", status="partially_filled")
    _insert_fill(db, fill_id="c1-f1", order_id="c1-o1", execution_id="case-1-single-partial", filled_quantity="0.4")

    # 2. Two partially filled legs -> False
    _insert_execution(db, execution_id="case-2-two-partial", status="partially_executed", outcome="partial_with_exposure", has_residual_exposure=True, started_at=BASE_TS + timedelta(seconds=1))
    _insert_order(db, order_id="c2-o1", execution_id="case-2-two-partial", exchange_id="binance", requested_quantity="1.0", status="partially_filled")
    _insert_fill(db, fill_id="c2-f1", order_id="c2-o1", execution_id="case-2-two-partial", exchange_id="binance", filled_quantity="0.2")
    _insert_order(db, order_id="c2-o2", execution_id="case-2-two-partial", exchange_id="kraken", side="sell", requested_quantity="1.0", status="partially_filled")
    _insert_fill(db, fill_id="c2-f2", order_id="c2-o2", execution_id="case-2-two-partial", exchange_id="kraken", side="sell", filled_quantity="0.8")

    # 3. Two fully filled legs -> False
    _insert_execution(db, execution_id="case-3-two-filled", status="completed", outcome="completed", started_at=BASE_TS + timedelta(seconds=2), completed_at=BASE_TS + timedelta(seconds=3))
    _insert_order(db, order_id="c3-o1", execution_id="case-3-two-filled", exchange_id="binance", requested_quantity="1.0", status="filled")
    _insert_fill(db, fill_id="c3-f1", order_id="c3-o1", execution_id="case-3-two-filled", exchange_id="binance", filled_quantity="1.0")
    _insert_order(db, order_id="c3-o2", execution_id="case-3-two-filled", exchange_id="kraken", side="sell", requested_quantity="1.0", status="filled")
    _insert_fill(db, fill_id="c3-f2", order_id="c3-o2", execution_id="case-3-two-filled", exchange_id="kraken", side="sell", filled_quantity="1.0")

    # 4. Two unfilled legs -> False
    _insert_execution(db, execution_id="case-4-two-unfilled", status="failed", outcome="failed_no_fills", started_at=BASE_TS + timedelta(seconds=4), completed_at=BASE_TS + timedelta(seconds=5))
    _insert_order(db, order_id="c4-o1", execution_id="case-4-two-unfilled", exchange_id="binance", requested_quantity="1.0", status="rejected")
    _insert_order(db, order_id="c4-o2", execution_id="case-4-two-unfilled", exchange_id="kraken", side="sell", requested_quantity="0", status="rejected")

    # 5. One fully filled + one unfilled leg -> True
    _insert_execution(db, execution_id="case-5-filled-unfilled", status="partially_executed", outcome="partial_with_exposure", has_residual_exposure=True, started_at=BASE_TS + timedelta(seconds=6))
    _insert_order(db, order_id="c5-o1", execution_id="case-5-filled-unfilled", exchange_id="binance", requested_quantity="1.0", status="filled")
    _insert_fill(db, fill_id="c5-f1", order_id="c5-o1", execution_id="case-5-filled-unfilled", exchange_id="binance", filled_quantity="1.0")
    _insert_order(db, order_id="c5-o2", execution_id="case-5-filled-unfilled", exchange_id="kraken", side="sell", requested_quantity="1.0", status="rejected")

    # 6. One fully filled + one partially filled leg -> True
    _insert_execution(db, execution_id="case-6-filled-partial", status="partially_executed", outcome="partial_with_exposure", has_residual_exposure=True, started_at=BASE_TS + timedelta(seconds=7))
    _insert_order(db, order_id="c6-o1", execution_id="case-6-filled-partial", exchange_id="binance", requested_quantity="1.0", status="filled")
    _insert_fill(db, fill_id="c6-f1", order_id="c6-o1", execution_id="case-6-filled-partial", exchange_id="binance", filled_quantity="1.0")
    _insert_order(db, order_id="c6-o2", execution_id="case-6-filled-partial", exchange_id="kraken", side="sell", requested_quantity="1.0", status="partially_filled")
    _insert_fill(db, fill_id="c6-f2", order_id="c6-o2", execution_id="case-6-filled-partial", exchange_id="kraken", side="sell", filled_quantity="0.5")

    # 7. One partially filled + one unfilled leg -> True
    _insert_execution(db, execution_id="case-7-partial-unfilled", status="partially_executed", outcome="partial_with_exposure", has_residual_exposure=True, started_at=BASE_TS + timedelta(seconds=8))
    _insert_order(db, order_id="c7-o1", execution_id="case-7-partial-unfilled", exchange_id="binance", requested_quantity="1.0", status="partially_filled")
    _insert_fill(db, fill_id="c7-f1", order_id="c7-o1", execution_id="case-7-partial-unfilled", exchange_id="binance", filled_quantity="0.5")
    _insert_order(db, order_id="c7-o2", execution_id="case-7-partial-unfilled", exchange_id="kraken", side="sell", requested_quantity="1.0", status="rejected")

    # 8. No orders -> None
    _insert_execution(db, execution_id="case-8-no-orders", status="failed", outcome="failed_no_fills", started_at=BASE_TS + timedelta(seconds=9), completed_at=BASE_TS + timedelta(seconds=10))

    rep = AnalyticsService(db).get_execution_performance_report("pf-perf")
    ml = {m.execution_id: m for m in rep.multi_leg_quality}

    assert ml["case-1-single-partial"].has_mixed_leg_fills is False
    assert ml["case-1-single-partial"].all_legs_filled is False
    assert ml["case-1-single-partial"].partially_filled_leg_count == 1

    assert ml["case-2-two-partial"].has_mixed_leg_fills is False
    assert ml["case-2-two-partial"].all_legs_filled is False
    assert ml["case-2-two-partial"].partially_filled_leg_count == 2

    assert ml["case-3-two-filled"].has_mixed_leg_fills is False
    assert ml["case-3-two-filled"].all_legs_filled is True
    assert ml["case-3-two-filled"].filled_leg_count == 2

    assert ml["case-4-two-unfilled"].has_mixed_leg_fills is False
    assert ml["case-4-two-unfilled"].all_legs_filled is False
    assert ml["case-4-two-unfilled"].unfilled_leg_count == 2

    assert ml["case-5-filled-unfilled"].has_mixed_leg_fills is True
    assert ml["case-5-filled-unfilled"].all_legs_filled is False

    assert ml["case-6-filled-partial"].has_mixed_leg_fills is True
    assert ml["case-6-filled-partial"].all_legs_filled is False

    assert ml["case-7-partial-unfilled"].has_mixed_leg_fills is True
    assert ml["case-7-partial-unfilled"].all_legs_filled is False

    assert ml["case-8-no-orders"].legs_available is False
    assert ml["case-8-no-orders"].has_mixed_leg_fills is None
    assert ml["case-8-no-orders"].all_legs_filled is None
