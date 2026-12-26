"""Tests for backtest metrics, chronological splits, and walk-forward validation (Milestone 10.3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from app.backtesting import BacktestMetrics, EquityPoint, compute_backtest_metrics
from app.validation import (
    SplitConfig,
    TimeWindow,
    WalkForwardConfig,
    WalkForwardValidator,
    WalkForwardWindow,
    create_chronological_splits,
    create_walk_forward_windows,
)


def test_backtest_metrics_separates_gross_and_net_and_handles_insufficient_data() -> None:
    t0 = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=10)
    curve = (
        EquityPoint(timestamp_utc=t0, equity=Decimal("1000"), drawdown=Decimal("0"), drawdown_percent=Decimal("0"), realized_pnl=Decimal("0")),
        EquityPoint(timestamp_utc=t0 + timedelta(days=2), equity=Decimal("1100"), drawdown=Decimal("0"), drawdown_percent=Decimal("0"), realized_pnl=Decimal("100")),
        EquityPoint(timestamp_utc=t0 + timedelta(days=5), equity=Decimal("990"), drawdown=Decimal("110"), drawdown_percent=Decimal("10"), realized_pnl=Decimal("-10")),
    )
    m = compute_backtest_metrics(
        currency="USDT",
        initial_equity=Decimal("1000"),
        final_equity=Decimal("1040"),
        gross_pnl=Decimal("50"),
        total_fees=Decimal("10"),
        trade_pnls=[Decimal("60"), Decimal("-20")],
        equity_curve=curve,
        rejected_opportunities=3,
        start_utc=t0,
        end_utc=t1,
    )
    assert m.gross_pnl == Decimal("50")
    assert m.total_fees == Decimal("10")
    assert m.net_pnl == Decimal("40")
    assert m.net_return_percent == Decimal("4")
    assert m.max_drawdown == Decimal("110")
    assert m.max_drawdown_percent == Decimal("10")
    assert m.win_rate == Decimal("0.5")
    assert m.profit_factor == Decimal("3")
    assert m.sharpe_ratio is not None
    assert m.annualized_return_percent is not None
    assert m.sufficient_sample is False
    assert "Insufficient sample size" in m.sample_note

    # Zero trades: win_rate, profit_factor, sharpe_ratio are explicitly None.
    empty = compute_backtest_metrics(
        currency="USDT",
        initial_equity=Decimal("1000"),
        final_equity=Decimal("1000"),
        gross_pnl=Decimal("0"),
        total_fees=Decimal("0"),
        trade_pnls=[],
        equity_curve=(),
        rejected_opportunities=0,
    )
    assert empty.win_rate is None
    assert empty.profit_factor is None
    assert empty.sharpe_ratio is None
    assert empty.annualized_return_percent is None


def test_chronological_splits_non_overlapping_with_purge_gap() -> None:
    start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=100)
    cfg = SplitConfig(
        train_fraction=Decimal("0.6"),
        validation_fraction=Decimal("0.2"),
        test_fraction=Decimal("0.2"),
        purge_gap_seconds=3600,
    )
    train, val, test = create_chronological_splits(start, end, cfg)
    assert train.start_utc == start
    assert (val.start_utc - train.end_utc).total_seconds() == 3600
    assert (test.start_utc - val.end_utc).total_seconds() == 3600
    assert test.end_utc == end

    with pytest.raises(ValidationError):
        SplitConfig(
            train_fraction=Decimal("0.5"),
            validation_fraction=Decimal("0.3"),
            test_fraction=Decimal("0.3"),
        )


def test_walk_forward_windows_rolling_anchored_and_leakage_guard() -> None:
    start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=10)

    rolling = create_walk_forward_windows(
        start,
        end,
        WalkForwardConfig(
            mode="rolling",
            train_window_seconds=4 * 3600,
            test_window_seconds=2 * 3600,
            step_seconds=2 * 3600,
            purge_gap_seconds=1800,
        ),
    )
    assert len(rolling) == 2
    assert rolling[0].train.start_utc < rolling[1].train.start_utc
    for w in rolling:
        assert (w.test.start_utc - w.train.end_utc).total_seconds() >= 1800

    anchored = create_walk_forward_windows(
        start,
        end,
        WalkForwardConfig(
            mode="anchored",
            train_window_seconds=4 * 3600,
            test_window_seconds=2 * 3600,
            step_seconds=2 * 3600,
            purge_gap_seconds=0,
        ),
    )
    assert len(anchored) == 3
    assert all(w.train.start_utc == start for w in anchored)

    with pytest.raises(ValidationError, match="DATA_LEAKAGE_DETECTED"):
        WalkForwardWindow(
            index=0,
            train=TimeWindow(start_utc=start, end_utc=start + timedelta(hours=4)),
            test=TimeWindow(start_utc=start + timedelta(hours=3), end_utc=start + timedelta(hours=5)),
            purge_gap_seconds=0,
        )


def test_walk_forward_validator_isolates_test_from_parameter_selection() -> None:
    start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=12)
    wf_cfg = WalkForwardConfig(
        mode="rolling",
        train_window_seconds=4 * 3600,
        test_window_seconds=2 * 3600,
        step_seconds=2 * 3600,
        purge_gap_seconds=0,
    )
    seen_calls: list[tuple[str, datetime, datetime, Decimal]] = []

    def _fake_eval(win: TimeWindow, params: dict[str, Any]) -> BacktestMetrics:
        thr = params["min_profit_percent"]
        duration_h = (win.end_utc - win.start_utc).total_seconds() / 3600
        kind = "train" if duration_h == 4 else "test"
        seen_calls.append((kind, win.start_utc, win.end_utc, thr))
        # On train windows, thr=0.5 wins; on test windows, thr=0.2 would have won if leaked!
        if kind == "train":
            pnl = Decimal("100") if thr == Decimal("0.5") else Decimal("20")
        else:
            pnl = Decimal("10") if thr == Decimal("0.5") else Decimal("500")
        return compute_backtest_metrics(
            currency="USDT",
            initial_equity=Decimal("1000"),
            final_equity=Decimal("1000") + pnl,
            gross_pnl=pnl,
            total_fees=Decimal("0"),
            trade_pnls=[pnl],
            equity_curve=(),
            rejected_opportunities=0,
        )

    validator = WalkForwardValidator(min_total_oos_trades=10)
    report = validator.validate(
        start_utc=start,
        end_utc=end,
        config=wf_cfg,
        param_grid=[
            {"min_profit_percent": Decimal("0.2")},
            {"min_profit_percent": Decimal("0.5")},
        ],
        evaluate_fn=_fake_eval,
    )
    assert report.test_period_isolated is True
    assert len(report.windows) == 4
    # Every test window must evaluate ONLY the parameter chosen on its train window (0.5).
    test_calls = [c for c in seen_calls if c[0] == "test"]
    assert len(test_calls) == 4
    assert all(c[3] == Decimal("0.5") for c in test_calls)
    assert report.aggregate_oos_net_pnl == Decimal("40")
    assert report.mean_return_degradation_percent == Decimal("9")
    assert report.sufficient_sample is False
    assert any("INSUFFICIENT_OOS_SAMPLE" in lim for lim in report.limitations)
