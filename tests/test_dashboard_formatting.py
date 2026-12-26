"""Exact Decimal financial formatting tests (Milestone 8.1)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.dashboard.formatting import format_amount, format_decimal


def test_exact_decimal_formatting() -> None:
    assert format_decimal(Decimal("0")) == "0"
    assert format_decimal(Decimal("0.0000")) == "0"
    assert format_decimal(Decimal("0.00000001")) == "0.00000001"
    assert format_decimal(Decimal("1234567890.1234500")) == "1,234,567,890.12345"
    assert format_decimal(Decimal("-42.50")) == "-42.5"
    assert format_decimal(Decimal("-0.00000012")) == "-0.00000012"
    assert format_decimal(Decimal("1E-10")) == "0.0000000001"


def test_format_amount_currency_separation_and_validation() -> None:
    assert format_amount(Decimal("1500.25"), "usdt") == "1,500.25 USDT"
    assert format_amount(Decimal("0.000499"), "btc") == "0.000499 BTC"

    with pytest.raises(ValueError):
        format_amount(Decimal("1"), "   ")
    with pytest.raises(ValueError):
        format_decimal(Decimal("NaN"))
    with pytest.raises(ValueError):
        format_decimal(Decimal("Infinity"))
    with pytest.raises(TypeError):
        format_decimal(1.25)  # type: ignore[arg-type]
