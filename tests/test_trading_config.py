"""Deterministic offline tests for Milestone 6.0 PaperTradingConfig."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.trading.config import PaperTradingConfig


class TestPaperTradingConfig:
    def test_disabled_by_default(self) -> None:
        cfg = PaperTradingConfig()
        assert cfg.enabled is False
        assert cfg.starting_balance is None
        assert cfg.base_currency == "USDT"
        assert cfg.fee_mode == "exchange_configured"
        assert cfg.slippage_mode == "order_book_only"
        assert cfg.max_order_book_age_seconds == 15
        assert cfg.max_execution_slippage_percent == Decimal("0.50")
        assert cfg.allow_partial_fills is False
        assert cfg.simulation_seed is None

    def test_requires_explicit_starting_balance_when_enabled(self) -> None:
        with pytest.raises(ValidationError):
            PaperTradingConfig(enabled=True)

    def test_valid_deterministic_enabled_config(self) -> None:
        cfg = PaperTradingConfig(
            enabled=True,
            starting_balance=Decimal("2000"),
            base_currency="inr",
            fee_mode="fixed_rate",
            slippage_mode="fixed_adverse_slippage",
            max_order_book_age_seconds=30,
            max_execution_slippage_percent=Decimal("0.25"),
            allow_partial_fills=True,
            simulation_seed=42,
        )
        assert cfg.enabled is True
        assert cfg.starting_balance == Decimal("2000")
        assert cfg.base_currency == "INR"
        assert cfg.simulation_seed == 42
        with pytest.raises(ValidationError):
            cfg.enabled = False  # type: ignore[misc]

    @pytest.mark.parametrize("bad_balance", [0, -100, "NaN", "Infinity", "-Infinity", True])
    def test_rejects_invalid_starting_balance(self, bad_balance: object) -> None:
        with pytest.raises(ValidationError):
            PaperTradingConfig(enabled=True, starting_balance=bad_balance)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_slippage", [-0.01, "100.01", "NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_invalid_slippage_percent(self, bad_slippage: object) -> None:
        with pytest.raises(ValidationError):
            PaperTradingConfig(max_execution_slippage_percent=bad_slippage)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_age", [0, -5, 3601, True, False])
    def test_rejects_invalid_order_book_age(self, bad_age: object) -> None:
        with pytest.raises(ValidationError):
            PaperTradingConfig(max_order_book_age_seconds=bad_age)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_seed", [-1, True, False])
    def test_rejects_invalid_simulation_seed(self, bad_seed: object) -> None:
        with pytest.raises(ValidationError):
            PaperTradingConfig(simulation_seed=bad_seed)  # type: ignore[arg-type]

    def test_forbids_credentials_and_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            PaperTradingConfig(api_key="secret")  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            PaperTradingConfig(api_secret="secret")  # type: ignore[call-arg]
