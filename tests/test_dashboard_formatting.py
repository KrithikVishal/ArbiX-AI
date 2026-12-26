"""Exact Decimal financial formatting tests (Milestone 8.1)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.dashboard.formatting import (
    format_amount,
    format_currency_map,
    format_decimal,
    format_percent,
    format_seconds,
)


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


def test_format_percent_seconds_and_currency_map() -> None:
    assert format_percent(None) == "Unavailable"
    assert format_percent(Decimal("0")) == "0%"
    assert format_percent(Decimal("0.4625")) == "46.25%"
    assert format_percent(Decimal("1")) == "100%"
    with pytest.raises(ValueError):
        format_percent(Decimal("NaN"))
    with pytest.raises(TypeError):
        format_percent(0.5)  # type: ignore[arg-type]

    assert format_seconds(None) == "Unavailable"
    assert format_seconds(Decimal("0")) == "0 s"
    assert format_seconds(Decimal("2.5")) == "2.5 s"
    assert format_seconds(Decimal("0.000125")) == "0.000125 s"

    assert format_currency_map({}) == ()
    assert format_currency_map({"usdt": Decimal("10.5"), "btc": Decimal("0.001")}) == (
        ("BTC", "0.001 BTC"),
        ("USDT", "10.5 USDT"),
    )
