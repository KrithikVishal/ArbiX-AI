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

    def test_rejects_exchange_symbol_and_side_mismatch_between_order_and_fill(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)
        order = _order(status="filled", created_at=t0, updated_at=t1)

        with pytest.raises(ValidationError, match="exchange_id"):
            PaperExecution(
                execution_id="exec-ex",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order,),
                fills=(_fill(exchange_id="kraken", filled_at=t1),),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )
        with pytest.raises(ValidationError, match="symbol"):
            PaperExecution(
                execution_id="exec-sym",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order,),
                fills=(_fill(symbol="ETH/USDT", filled_at=t1),),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )
        with pytest.raises(ValidationError, match="side"):
            PaperExecution(
                execution_id="exec-side",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order,),
                fills=(_fill(side="sell", filled_at=t1),),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )

    def test_rejects_invalid_fill_and_execution_timestamps(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=2)
        t2 = t0 + timedelta(seconds=5)
        order = _order(status="filled", created_at=t1, updated_at=t2)

        # Fill before order creation timestamp
        with pytest.raises(ValidationError, match="created_at"):
            PaperExecution(
                execution_id="exec-ts-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order,),
                fills=(_fill(filled_at=t0),),
                status="completed",
                started_at=t0,
                completed_at=t2,
            )

        # Fill before execution started_at
        order2 = _order(status="filled", created_at=t0, updated_at=t2)
        with pytest.raises(ValidationError, match="started_at"):
            PaperExecution(
                execution_id="exec-ts-2",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order2,),
                fills=(_fill(filled_at=t0),),
                status="completed",
                started_at=t1,
                completed_at=t2,
            )

        # Fill after execution completed_at
        with pytest.raises(ValidationError, match="completed_at"):
            PaperExecution(
                execution_id="exec-ts-3",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order2,),
                fills=(_fill(filled_at=t2 + timedelta(seconds=1)),),
                status="completed",
                started_at=t0,
                completed_at=t2,
            )

        # Execution completed_at before started_at
        with pytest.raises(ValidationError, match="cannot be earlier than started_at"):
            PaperExecution(
                execution_id="exec-ts-4",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order2,),
                fills=(_fill(filled_at=t1),),
                status="completed",
                started_at=t2,
                completed_at=t0,
            )

    def test_rejects_single_or_aggregate_fill_exceeding_requested_quantity(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)
        order = _order(requested_quantity=Decimal("0.01"), status="filled", created_at=t0, updated_at=t1)

        with pytest.raises(ValidationError, match="exceeds requested_quantity"):
            PaperExecution(
                execution_id="exec-over-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order,),
                fills=(_fill(filled_quantity=Decimal("0.011"), filled_at=t1),),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )

        with pytest.raises(ValidationError, match="exceeds requested_quantity"):
            PaperExecution(
                execution_id="exec-over-2",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(order,),
                fills=(
                    _fill(fill_id="f1", filled_quantity=Decimal("0.006"), filled_at=t1),
                    _fill(fill_id="f2", filled_quantity=Decimal("0.005"), filled_at=t1),
                ),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )

    def test_accepts_multiple_fills_summing_exactly_to_requested_quantity(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)
        order = _order(requested_quantity=Decimal("0.3"), status="filled", created_at=t0, updated_at=t1)
        execution = PaperExecution(
            execution_id="exec-exact",
            opportunity_id="opp-1",
            risk_assessment=_approved_assessment(),
            orders=(order,),
            fills=(
                _fill(fill_id="f1", filled_quantity=Decimal("0.1"), filled_at=t1),
                _fill(fill_id="f2", filled_quantity=Decimal("0.2"), filled_at=t1),
            ),
            status="completed",
            started_at=t0,
            completed_at=t1,
        )
        assert execution.status == "completed"

    def test_validates_order_status_against_aggregate_fills(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)

        # filled order with insufficient quantity
        with pytest.raises(ValidationError, match="must exactly equal"):
            PaperExecution(
                execution_id="exec-st-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="filled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
                fills=(_fill(filled_quantity=Decimal("0.009"), filled_at=t1),),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )

        # pending order with fills
        with pytest.raises(ValidationError, match="Pending order"):
            PaperExecution(
                execution_id="exec-st-2",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="pending", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
                fills=(_fill(filled_quantity=Decimal("0.005"), filled_at=t1),),
                status="partially_executed",
                started_at=t0,
            )

        # rejected order with fills
        with pytest.raises(ValidationError, match="Rejected order"):
            PaperExecution(
                execution_id="exec-st-3",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="rejected", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
                fills=(_fill(filled_quantity=Decimal("0.005"), filled_at=t1),),
                status="failed",
                started_at=t0,
                completed_at=t1,
                failure_reasons=("REJECTED_BY_SIMULATOR",),
            )

        # cancelled order with full fill rejected
        with pytest.raises(ValidationError, match="Cancelled order"):
            PaperExecution(
                execution_id="exec-st-4",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="cancelled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
                fills=(_fill(filled_quantity=Decimal("0.01"), filled_at=t1),),
                status="cancelled",
                started_at=t0,
                completed_at=t1,
            )

        # cancelled order with partial fill accepted
        exec_partial_cancel = PaperExecution(
            execution_id="exec-st-5",
            opportunity_id="opp-1",
            risk_assessment=_approved_assessment(),
            orders=(_order(status="cancelled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
            fills=(_fill(filled_quantity=Decimal("0.004"), filled_at=t1),),
            status="cancelled",
            started_at=t0,
            completed_at=t1,
        )
        assert exec_partial_cancel.status == "cancelled"

    def test_completed_execution_rejects_pending_partial_or_unfilled_orders(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)

        # completed with pending order (no fills)
        with pytest.raises(ValidationError, match="at least one fill"):
            PaperExecution(
                execution_id="exec-comp-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="pending", created_at=t0, updated_at=t1),),
                fills=(),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )

        # completed with partially_filled order
        with pytest.raises(ValidationError, match="every order to be filled"):
            PaperExecution(
                execution_id="exec-comp-2",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="partially_filled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
                fills=(_fill(filled_quantity=Decimal("0.005"), filled_at=t1),),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )

        # completed with multiple orders where one is unfilled
        with pytest.raises(ValidationError, match="every order to be filled"):
            PaperExecution(
                execution_id="exec-comp-3",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(
                    _order(order_id="ord-1", status="filled", created_at=t0, updated_at=t1),
                    _order(order_id="ord-2", status="pending", created_at=t0, updated_at=t1),
                ),
                fills=(_fill(order_id="ord-1", filled_at=t1),),
                status="completed",
                started_at=t0,
                completed_at=t1,
            )

    def test_cancelled_and_failed_and_pending_lifecycle_consistency(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)

        # cancelled without completed_at
        with pytest.raises(ValidationError, match="completed_at"):
            PaperExecution(
                execution_id="exec-c-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="cancelled", created_at=t0, updated_at=t1),),
                status="cancelled",
                started_at=t0,
                completed_at=None,
            )

        # cancelled with failure_reasons
        with pytest.raises(ValidationError, match="failure_reasons"):
            PaperExecution(
                execution_id="exec-c-2",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="cancelled", created_at=t0, updated_at=t1),),
                status="cancelled",
                started_at=t0,
                completed_at=t1,
                failure_reasons=("SHOULD_NOT_BE_HERE",),
            )

        # cancelled with pending order
        with pytest.raises(ValidationError, match="active orders"):
            PaperExecution(
                execution_id="exec-c-3",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="pending", created_at=t0, updated_at=t1),),
                status="cancelled",
                started_at=t0,
                completed_at=t1,
            )

        # failed without completed_at
        with pytest.raises(ValidationError, match="completed_at"):
            PaperExecution(
                execution_id="exec-f-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                status="failed",
                started_at=t0,
                completed_at=None,
                failure_reasons=("INSUFFICIENT_DEPTH",),
            )

        # valid failed execution
        failed_exec = PaperExecution(
            execution_id="exec-f-ok",
            opportunity_id="opp-1",
            risk_assessment=_approved_assessment(),
            orders=(_order(status="rejected", created_at=t0, updated_at=t1),),
            status="failed",
            started_at=t0,
            completed_at=t1,
            failure_reasons=("INSUFFICIENT_DEPTH",),
        )
        assert failed_exec.status == "failed"

        # partially_executed with completed_at rejected
        with pytest.raises(ValidationError, match="cannot set completed_at"):
            PaperExecution(
                execution_id="exec-p-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="partially_filled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
                fills=(_fill(filled_quantity=Decimal("0.004"), filled_at=t1),),
                status="partially_executed",
                started_at=t0,
                completed_at=t1,
            )

        # pending with fills rejected
        with pytest.raises(ValidationError, match="cannot contain fills"):
            PaperExecution(
                execution_id="exec-pend-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="filled", created_at=t0, updated_at=t1),),
                fills=(_fill(filled_at=t1),),
                status="pending",
                started_at=t0,
            )

    def test_terminal_executions_reject_active_orders(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)

        # failed with pending order
        with pytest.raises(ValidationError, match="active orders"):
            PaperExecution(
                execution_id="exec-fa-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="pending", created_at=t0, updated_at=t1),),
                status="failed",
                started_at=t0,
                completed_at=t1,
                failure_reasons=("TIMEOUT",),
            )

        # failed with partially_filled order
        with pytest.raises(ValidationError, match="active orders"):
            PaperExecution(
                execution_id="exec-fa-2",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="partially_filled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
                fills=(_fill(filled_quantity=Decimal("0.004"), filled_at=t1),),
                status="failed",
                started_at=t0,
                completed_at=t1,
                failure_reasons=("PARTIAL_TIMEOUT",),
            )

        # cancelled with partially_filled order
        with pytest.raises(ValidationError, match="active orders"):
            PaperExecution(
                execution_id="exec-ca-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="partially_filled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),),
                fills=(_fill(filled_quantity=Decimal("0.004"), filled_at=t1),),
                status="cancelled",
                started_at=t0,
                completed_at=t1,
            )

    def test_valid_terminal_executions_with_multiple_order_states(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)

        # failed execution with one filled leg and one rejected leg
        failed_multi = PaperExecution(
            execution_id="exec-fm-1",
            opportunity_id="opp-1",
            risk_assessment=_approved_assessment(),
            orders=(
                _order(order_id="ord-1", status="filled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),
                _order(order_id="ord-2", status="rejected", exchange_id="kraken", side="sell", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),
            ),
            fills=(_fill(order_id="ord-1", filled_quantity=Decimal("0.01"), filled_at=t1),),
            status="failed",
            started_at=t0,
            completed_at=t1,
            failure_reasons=("  SELL_LEG_REJECTED  ",),
        )
        assert failed_multi.status == "failed"
        assert failed_multi.failure_reasons == ("SELL_LEG_REJECTED",)

        # cancelled execution with one filled leg and one cancelled leg
        cancelled_multi = PaperExecution(
            execution_id="exec-cm-1",
            opportunity_id="opp-1",
            risk_assessment=_approved_assessment(),
            orders=(
                _order(order_id="ord-1", status="filled", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),
                _order(order_id="ord-2", status="cancelled", exchange_id="kraken", side="sell", requested_quantity=Decimal("0.01"), created_at=t0, updated_at=t1),
            ),
            fills=(_fill(order_id="ord-1", filled_quantity=Decimal("0.01"), filled_at=t1),),
            status="cancelled",
            started_at=t0,
            completed_at=t1,
        )
        assert cancelled_multi.status == "cancelled"

    def test_validates_order_timestamps_against_execution_timestamps(self) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=2)
        t2 = t0 + timedelta(seconds=5)

        # order created before execution started_at
        with pytest.raises(ValidationError, match="cannot precede execution started_at"):
            PaperExecution(
                execution_id="exec-ot-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="pending", created_at=t0, updated_at=t1),),
                status="pending",
                started_at=t1,
            )

        # order created after execution completed_at
        with pytest.raises(ValidationError, match="cannot follow execution completed_at"):
            PaperExecution(
                execution_id="exec-ot-2",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="rejected", created_at=t2 + timedelta(seconds=1), updated_at=t2 + timedelta(seconds=2)),),
                status="failed",
                started_at=t0,
                completed_at=t2,
                failure_reasons=("LATE_ORDER",),
            )

        # order updated after execution completed_at
        with pytest.raises(ValidationError, match="cannot follow execution completed_at"):
            PaperExecution(
                execution_id="exec-ot-3",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="rejected", created_at=t0, updated_at=t2 + timedelta(seconds=1)),),
                status="failed",
                started_at=t0,
                completed_at=t2,
                failure_reasons=("LATE_UPDATE",),
            )

    @pytest.mark.parametrize("bad_reasons", [("",), ("   ",), ("VALID", "  \t  ")])
    def test_rejects_empty_or_whitespace_failure_reasons(self, bad_reasons: tuple[str, ...]) -> None:
        t0 = _utc_now()
        t1 = t0 + timedelta(seconds=1)
        with pytest.raises(ValidationError, match="empty or whitespace-only"):
            PaperExecution(
                execution_id="exec-fr-1",
                opportunity_id="opp-1",
                risk_assessment=_approved_assessment(),
                orders=(_order(status="rejected", created_at=t0, updated_at=t1),),
                status="failed",
                started_at=t0,
                completed_at=t1,
                failure_reasons=bad_reasons,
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

    def test_currency_aggregations_are_deeply_immutable(self) -> None:
        source_fees = {"usdt": Decimal("1.25")}
        source_notional = {"usdt": Decimal("4500")}
        summary = ExecutionSummary(
            execution_count=1,
            completed_count=1,
            failed_count=0,
            partially_executed_count=0,
            total_filled_quantity=Decimal("0.05"),
            total_fees_by_currency=source_fees,
            total_notional_by_quote_currency=source_notional,
        )

        # Mutating caller dictionaries does not affect the summary
        source_fees["usdt"] = Decimal("999")
        source_notional["eth"] = Decimal("100")
        assert summary.total_fees_by_currency["USDT"] == Decimal("1.25")
        assert "ETH" not in summary.total_notional_by_quote_currency

        # Direct mutation on both summary mappings is rejected
        with pytest.raises(TypeError):
            summary.total_fees_by_currency["USDT"] = Decimal("0")  # type: ignore[index]
        with pytest.raises(TypeError):
            del summary.total_fees_by_currency["USDT"]  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            summary.total_notional_by_quote_currency["USDT"] = Decimal("0")  # type: ignore[index]
        with pytest.raises(TypeError):
            del summary.total_notional_by_quote_currency["USDT"]  # type: ignore[attr-defined]

    def test_summary_serializes_and_round_trips_cleanly(self) -> None:
        summary = ExecutionSummary(
            execution_count=1,
            completed_count=1,
            failed_count=0,
            partially_executed_count=0,
            total_filled_quantity=Decimal("0.05"),
            total_fees_by_currency={"usdt": Decimal("1.25")},
            total_notional_by_quote_currency={"usdt": Decimal("4500")},
        )
        dumped = summary.model_dump()
        assert dumped["total_fees_by_currency"] == {"USDT": Decimal("1.25")}
        assert dumped["total_notional_by_quote_currency"] == {"USDT": Decimal("4500")}
        assert isinstance(dumped["total_fees_by_currency"], dict)

        json_str = summary.model_dump_json()
        restored = ExecutionSummary.model_validate_json(json_str)
        assert restored == summary
        with pytest.raises(TypeError):
            restored.total_fees_by_currency["USDT"] = Decimal("0")  # type: ignore[index]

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
