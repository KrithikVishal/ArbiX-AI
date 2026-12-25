"""Unit tests for configurable per-exchange taker fee calculations."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.risk.fees import FeeSchedule, apply_output_fee


class TestFeeSchedule:
    def test_different_exchange_fee_configurations(self) -> None:
        schedule = FeeSchedule(
            exchange_taker_fees={
                "Binance": Decimal("0.001"),
                "KRAKEN": "0.0026",
            }
        )
        assert schedule.get_taker_fee("binance") == Decimal("0.001")
        assert schedule.get_taker_fee("kraken") == Decimal("0.0026")

    def test_uses_explicit_default_when_exchange_not_listed(self) -> None:
        schedule = FeeSchedule(
            exchange_taker_fees={"binance": Decimal("0.001")},
            default_taker_fee=Decimal("0.002"),
        )
        assert schedule.get_taker_fee("other_exchange") == Decimal("0.002")

    def test_raises_key_error_when_no_fee_configured(self) -> None:
        schedule = FeeSchedule()
        with pytest.raises(KeyError, match="No taker fee configured"):
            schedule.get_taker_fee("binance")

    @pytest.mark.parametrize("bad_fee", ["-0.001", "1.0", "1.5", "NaN", "Infinity"])
    def test_rejects_invalid_fee_rates(self, bad_fee: str) -> None:
        with pytest.raises(ValidationError):
            FeeSchedule(exchange_taker_fees={"binance": bad_fee})


class TestApplyOutputFee:
    def test_deducts_fee_from_output_using_decimal(self) -> None:
        gross = Decimal("100.00")
        net, fee = apply_output_fee(gross, Decimal("0.001"))
        assert fee == Decimal("0.10000")
        assert net == Decimal("99.90000")
        assert net + fee == gross

    def test_zero_fee_leaves_output_unchanged(self) -> None:
        gross = Decimal("1.23456789")
        net, fee = apply_output_fee(gross, Decimal("0"))
        assert fee == Decimal("0")
        assert net == gross

    def test_rejects_negative_gross_output(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            apply_output_fee(Decimal("-1"), Decimal("0.001"))
