"""Deterministic offline tests for Milestone 6.1 ExecutionFeeCalculator."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.risk.fees import FeeSchedule
from app.trading.exceptions import ExecutionValidationError
from app.trading.fees import ExecutionFeeCalculator, parse_spot_symbol


class TestParseSpotSymbol:
    def test_parses_and_normalizes_spot_symbol(self) -> None:
        assert parse_spot_symbol("btc/usdt") == ("BTC", "USDT")
        assert parse_spot_symbol("  eth / btc ") == ("ETH", "BTC")

    @pytest.mark.parametrize("bad_symbol", ["", "BTCUSDT", "BTC/", "/USDT", "BTC/USDT/EUR"])
    def test_rejects_malformed_symbol(self, bad_symbol: str) -> None:
        with pytest.raises(ExecutionValidationError):
            parse_spot_symbol(bad_symbol)


class TestExecutionFeeCalculator:
    def test_fixed_rate_buy_and_sell_fee_calculation(self) -> None:
        calc = ExecutionFeeCalculator(
            "fixed_rate",
            fixed_fee_rate=Decimal("0.001"),
        )
        buy_fee, buy_ccy = calc.calculate_fill_fee(
            exchange_id="binance",
            symbol="BTC/USDT",
            side="buy",
            filled_quantity=Decimal("0.5"),
            fill_price=Decimal("90000"),
        )
        # Buy output is BASE (BTC): 0.5 * 0.001 = 0.0005 BTC
        assert buy_ccy == "BTC"
        assert buy_fee == Decimal("0.0005")

        sell_fee, sell_ccy = calc.calculate_fill_fee(
            exchange_id="binance",
            symbol="BTC/USDT",
            side="sell",
            filled_quantity=Decimal("0.5"),
            fill_price=Decimal("90000"),
        )
        # Sell output is QUOTE (USDT): (0.5 * 90000) * 0.001 = 45 USDT
        assert sell_ccy == "USDT"
        assert sell_fee == Decimal("45.000")

    def test_exchange_configured_uses_per_exchange_fee_schedule(self) -> None:
        schedule = FeeSchedule(
            exchange_taker_fees={
                "binance": Decimal("0.001"),
                "kraken": Decimal("0.0026"),
            }
        )
        calc = ExecutionFeeCalculator("exchange_configured", fee_schedule=schedule)
        assert calc.resolve_fee_rate("Binance") == Decimal("0.001")
        assert calc.resolve_fee_rate("kraken") == Decimal("0.0026")

        fee_kraken, ccy = calc.calculate_fill_fee(
            exchange_id="kraken",
            symbol="ETH/USDT",
            side="sell",
            filled_quantity=Decimal("2"),
            fill_price=Decimal("3000"),
        )
        assert ccy == "USDT"
        assert fee_kraken == Decimal("15.6000")

    def test_missing_exchange_fee_configuration_is_rejected(self) -> None:
        schedule = FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")})
        calc = ExecutionFeeCalculator("exchange_configured", fee_schedule=schedule)
        with pytest.raises(ExecutionValidationError, match="MISSING_FEE_CONFIGURATION"):
            calc.resolve_fee_rate("coinbase")

    def test_missing_schedule_or_fixed_rate_is_rejected(self) -> None:
        with pytest.raises(ExecutionValidationError):
            ExecutionFeeCalculator("exchange_configured", fee_schedule=None)
        with pytest.raises(ExecutionValidationError):
            ExecutionFeeCalculator("fixed_rate", fixed_fee_rate=None)

    @pytest.mark.parametrize(
        "bad_rate",
        [Decimal("-0.001"), Decimal("1"), Decimal("1.5"), Decimal("NaN"), Decimal("Infinity")],
    )
    def test_invalid_fixed_fee_rate_is_rejected(self, bad_rate: Decimal) -> None:
        with pytest.raises((ExecutionValidationError, ValueError)):
            ExecutionFeeCalculator("fixed_rate", fixed_fee_rate=bad_rate)

    def test_zero_fee_rate_allowed_when_explicitly_configured(self) -> None:
        calc = ExecutionFeeCalculator("fixed_rate", fixed_fee_rate=Decimal("0"))
        fee, ccy = calc.calculate_fill_fee(
            exchange_id="binance",
            symbol="BTC/USDT",
            side="buy",
            filled_quantity=Decimal("1"),
            fill_price=Decimal("90000"),
        )
        assert fee == Decimal("0")
        assert ccy == "BTC"

    def test_rejects_non_positive_quantity_or_price(self) -> None:
        calc = ExecutionFeeCalculator("fixed_rate", fixed_fee_rate=Decimal("0.001"))
        with pytest.raises(ExecutionValidationError):
            calc.calculate_fill_fee(
                exchange_id="binance",
                symbol="BTC/USDT",
                side="buy",
                filled_quantity=Decimal("0"),
                fill_price=Decimal("90000"),
            )
        with pytest.raises(ExecutionValidationError):
            calc.calculate_fill_fee(
                exchange_id="binance",
                symbol="BTC/USDT",
                side="buy",
                filled_quantity=Decimal("1"),
                fill_price=Decimal("-90000"),
            )
