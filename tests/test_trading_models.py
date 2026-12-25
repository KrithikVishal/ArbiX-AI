"""Deterministic offline tests for Milestone 6.0 paper-trading models."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.risk.models import RiskAssessment
from app.trading.models import ExecutionSummary, PaperExecution, PaperFill, PaperOrder


def _utc_now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _approved_assessment() -> RiskAssessment:
    return RiskAssessment(
        approved=True,
        risk_status="approved",
        rejection_reasons=(),
        currency="USDT",
        evaluated_notional=Decimal("500"),
        evaluated_net_profit=Decimal("10"),
        evaluated_net_return_percent=Decimal("2.00"),
        evaluation_timestamp=_utc_now(),
    )


def _order(**overrides: object) -> PaperOrder:
    data: dict[str, object] = {
        "order_id": "ord-1",
        "opportunity_id": "opp-1",
        "exchange_id": "Binance",
        "symbol": "btc/usdt",
        "side": "buy",
        "order_type": "market",
        "requested_quantity": Decimal("0.01"),
        "status": "pending",
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
    }
    data.update(overrides)
    return PaperOrder(**data)  # type: ignore[arg-type]


def _fill(**overrides: object) -> PaperFill:
    data: dict[str, object] = {
        "fill_id": "fill-1",
        "order_id": "ord-1",
        "exchange_id": "Binance",
        "symbol": "btc/usdt",
        "side": "buy",
        "filled_quantity": Decimal("0.01"),
        "fill_price": Decimal("90000"),
        "fee_amount": Decimal("0.00001"),
        "fee_currency": "btc",
        "filled_at": _utc_now(),
    }
    data.update(overrides)
    return PaperFill(**data)  # type: ignore[arg-type]


class TestPaperOrder:
    def test_valid_order_normalizes_fields_and_is_immutable(self) -> None:
        order = _order()
        assert order.exchange_id == "binance"
        assert order.symbol == "BTC/USDT"
        assert order.requested_quantity == Decimal("0.01")
        assert order.created_at.tzinfo == timezone.utc
        with pytest.raises(ValidationError):
            order.status = "filled"  # type: ignore[misc]

    @pytest.mark.parametrize("bad_qty", [0, -1, "-0.001", "NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_invalid_quantities(self, bad_qty: object) -> None:
        with pytest.raises(ValidationError):
            _order(requested_quantity=bad_qty)

    def test_rejects_naive_timestamps(self) -> None:
        naive = datetime(2026, 12, 25, 12, 0, 0)
        with pytest.raises(ValidationError):
            _order(created_at=naive, updated_at=naive)

    def test_normalizes_non_utc_timestamp_to_utc(self) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        created = datetime(2026, 12, 25, 17, 30, 0, tzinfo=ist)
        updated = datetime(2026, 12, 25, 17, 31, 0, tzinfo=ist)
        order = _order(created_at=created, updated_at=updated)
        assert order.created_at == datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
        assert order.updated_at == datetime(2026, 12, 25, 12, 1, 0, tzinfo=timezone.utc)

    def test_rejects_updated_at_before_created_at(self) -> None:
        with pytest.raises(ValidationError):
            _order(
                created_at=_utc_now(),
                updated_at=_utc_now() - timedelta(seconds=1),
            )

    @pytest.mark.parametrize("bad_status", ["open", "done", "", "FILLED"])
    def test_rejects_invalid_status(self, bad_status: object) -> None:
        with pytest.raises(ValidationError):
            _order(status=bad_status)

    def test_rejects_empty_exchange_and_malformed_symbol(self) -> None:
        with pytest.raises(ValidationError):
            _order(exchange_id="   ")
        with pytest.raises(ValidationError):
            _order(symbol="BTCUSDT")


class TestPaperFill:
    def test_valid_fill_normalizes_and_is_immutable(self) -> None:
        fill = _fill()
        assert fill.exchange_id == "binance"
        assert fill.symbol == "BTC/USDT"
        assert fill.fee_currency == "BTC"
        assert fill.filled_at.tzinfo == timezone.utc
        with pytest.raises(ValidationError):
            fill.fee_amount = Decimal("1")  # type: ignore[misc]

    @pytest.mark.parametrize("bad", [0, -1, "NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_invalid_quantity_and_price(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            _fill(filled_quantity=bad)
        with pytest.raises(ValidationError):
            _fill(fill_price=bad)

    @pytest.mark.parametrize("bad_fee", [-1, "-0.01", "NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_negative_or_non_finite_fee(self, bad_fee: object) -> None:
        with pytest.raises(ValidationError):
            _fill(fee_amount=bad_fee)

    def test_allows_zero_fee(self) -> None:
        fill = _fill(fee_amount=Decimal("0"))
        assert fill.fee_amount == Decimal("0")

    def test_rejects_naive_fill_timestamp(self) -> None:
        with pytest.raises(ValidationError):
            _fill(filled_at=datetime(2026, 12, 25, 12, 0, 0))


class TestPaperExecution:
    def test_valid_completed_execution(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)
        order = _order(status="filled", created_at=t0, updated_at=t1)
        fill = _fill(filled_at=t1)
        execution = PaperExecution(
            execution_id="exec-1",
            opportunity_id="opp-1",
            risk_assessment=_approved_assessment(),
            orders=(order,),
            fills=(fill,),
            status="completed",
            started_at=t0,
            completed_at=t1,
            failure_reasons=(),
        )
        assert execution.status == "completed"
        assert execution.risk_assessment.approved is True
        with pytest.raises(ValidationError):
            execution.status = "failed"  # type: ignore[misc]

    def test_rejects_completed_without_fills_or_completed_at(self) -> None:
        t0 = _utc_now()
        order = _order(created_at=t0, updated_at=t0)
        with pytest.raises(ValidationError):
            PaperExecution(
                execution_id="exec-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order,),
                fills=(),
                status="completed",
                started_at=t0,
                completed_at=t0,
            )
        with pytest.raises(ValidationError):
            PaperExecution(
                execution_id="exec-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order,),
                fills=(_fill(filled_at=t0),),
                status="completed",
                started_at=t0,
                completed_at=None,
            )

    def test_rejects_failed_without_failure_reasons(self) -> None:
        with pytest.raises(ValidationError):
            PaperExecution(
                execution_id="exec-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                status="failed",
                started_at=_utc_now(),
                failure_reasons=(),
            )

    def test_rejects_duplicate_order_ids_and_unknown_fill_order_id(self) -> None:
        t0 = _utc_now()
        with pytest.raises(ValidationError):
            PaperExecution(
                execution_id="exec-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(order_id="dup"), _order(order_id="dup")),
                status="pending",
                started_at=t0,
            )
        with pytest.raises(ValidationError):
            PaperExecution(
                execution_id="exec-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(order_id="ord-1"),),
                fills=(_fill(order_id="missing-ord"),),
                status="partially_executed",
                started_at=t0,
            )

    def test_rejects_order_opportunity_id_mismatch(self) -> None:
        with pytest.raises(ValidationError):
            PaperExecution(
                execution_id="exec-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(opportunity_id="opp-other"),),
                status="pending",
                started_at=_utc_now(),
            )


class TestExecutionSummary:
    def test_valid_summary_normalizes_currency_keys(self) -> None:
        summary = ExecutionSummary(
            execution_count=3,
            completed_count=1,
            failed_count=1,
            partially_executed_count=1,
            total_filled_quantity=Decimal("0.05"),
            total_fees_by_currency={"usdt": Decimal("1.25"), "btc": Decimal("0.0001")},
            total_notional_by_quote_currency={"usdt": Decimal("4500")},
        )
        assert summary.total_fees_by_currency == {
            "USDT": Decimal("1.25"),
            "BTC": Decimal("0.0001"),
        }
        assert summary.total_notional_by_quote_currency == {"USDT": Decimal("4500")}

    def test_rejects_case_collision_in_currency_maps(self) -> None:
        with pytest.raises(ValidationError):
            ExecutionSummary(
                execution_count=1,
                completed_count=1,
                failed_count=0,
                partially_executed_count=0,
                total_fees_by_currency={"USDT": Decimal("1"), "usdt": Decimal("2")},
            )

    def test_rejects_counts_exceeding_execution_count(self) -> None:
        with pytest.raises(ValidationError):
            ExecutionSummary(
                execution_count=1,
                completed_count=1,
                failed_count=1,
                partially_executed_count=0,
            )

    def test_rejects_negative_or_non_finite_summary_values(self) -> None:
        with pytest.raises(ValidationError):
            ExecutionSummary(
                execution_count=0,
                completed_count=0,
                failed_count=0,
                partially_executed_count=0,
                total_filled_quantity=Decimal("NaN"),
            )
        with pytest.raises(ValidationError):
            ExecutionSummary(
                execution_count=0,
                completed_count=0,
                failed_count=0,
                partially_executed_count=0,
                total_fees_by_currency={"USDT": Decimal("-0.01")},
            )
