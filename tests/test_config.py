"""Unit tests for ArbiX AI configuration validation."""

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings


class TestConfigDefaultsAndValidOverrides:
    def test_default_settings(self) -> None:
        settings = Settings()
        assert settings.APP_NAME == "ArbiX AI"
        assert settings.ENVIRONMENT == "development"
        assert settings.TRADING_MODE == "paper"
        assert settings.INITIAL_BALANCE_INR == Decimal("2000")
        assert settings.DATABASE_URL == "sqlite:///data/arbix_ai.db"
        assert settings.ENABLE_AI_ANALYST is False
        assert settings.MIN_PROFIT_PERCENT == Decimal("0.30")
        assert settings.MAX_TRADE_PERCENT == Decimal("10.0")
        assert settings.MAX_DAILY_LOSS_PERCENT == Decimal("2.0")
        assert settings.MAX_MARKET_DATA_AGE_SECONDS == 15

    def test_valid_custom_settings(self) -> None:
        settings = Settings(
            APP_NAME="ArbiX Test",
            ENVIRONMENT="TESTING",
            TRADING_MODE="PAPER",
            INITIAL_BALANCE_INR="5000.50",
            DATABASE_URL="sqlite:///:memory:",
            ENABLE_AI_ANALYST="true",
            MIN_PROFIT_PERCENT="0.50",
            MAX_TRADE_PERCENT="15",
            MAX_DAILY_LOSS_PERCENT="3.5",
            MAX_MARKET_DATA_AGE_SECONDS=30,
        )
        assert settings.APP_NAME == "ArbiX Test"
        assert settings.ENVIRONMENT == "testing"
        assert settings.TRADING_MODE == "paper"
        assert settings.INITIAL_BALANCE_INR == Decimal("5000.50")
        assert settings.ENABLE_AI_ANALYST is True
        assert settings.MAX_MARKET_DATA_AGE_SECONDS == 30

    def test_from_env_file_and_process_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "\n".join(
                [
                    "# comment line",
                    "APP_NAME='ArbiX File'",
                    "TRADING_MODE=paper",
                    "INITIAL_BALANCE_INR=3500",
                    "ENABLE_AI_ANALYST=false",
                ]
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("INITIAL_BALANCE_INR", "4000")

        settings = Settings.from_env(env_file=env_file)
        assert settings.APP_NAME == "ArbiX File"
        assert settings.INITIAL_BALANCE_INR == Decimal("4000")
        assert settings.ENABLE_AI_ANALYST is False

    def test_get_settings_is_cached(self) -> None:
        get_settings.cache_clear()
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

    def test_settings_are_immutable(self) -> None:
        settings = Settings()
        with pytest.raises(ValidationError):
            settings.INITIAL_BALANCE_INR = Decimal("9999")  # type: ignore[misc]


class TestInvalidConfigurations:
    @pytest.mark.parametrize("bad_mode", ["live", "real", "production", "margin", "", 123])
    def test_rejects_non_paper_trading_mode(self, bad_mode: object) -> None:
        with pytest.raises(ValidationError, match="TRADING_MODE|paper"):
            Settings(TRADING_MODE=bad_mode)  # type: ignore[arg-type]

    def test_rejects_invalid_environment(self) -> None:
        with pytest.raises(ValidationError):
            Settings(ENVIRONMENT="local")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_balance", [0, -100, "-0.01"])
    def test_rejects_non_positive_balance(self, bad_balance: object) -> None:
        with pytest.raises(ValidationError):
            Settings(INITIAL_BALANCE_INR=bad_balance)  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["MIN_PROFIT_PERCENT", "MAX_TRADE_PERCENT", "MAX_DAILY_LOSS_PERCENT"])
    @pytest.mark.parametrize("bad_value", [0, -1, 100.01])
    def test_rejects_out_of_range_percentages(self, field: str, bad_value: object) -> None:
        with pytest.raises(ValidationError):
            Settings(**{field: bad_value})  # type: ignore[arg-type]

    def test_rejects_invalid_database_url(self) -> None:
        with pytest.raises(ValidationError, match="DATABASE_URL"):
            Settings(DATABASE_URL="data/arbix_ai.db")

    @pytest.mark.parametrize("bad_age", [0, -5, 3601])
    def test_rejects_invalid_max_market_data_age(self, bad_age: int) -> None:
        with pytest.raises(ValidationError):
            Settings(MAX_MARKET_DATA_AGE_SECONDS=bad_age)

    def test_rejects_unknown_extra_keys(self) -> None:
        with pytest.raises(ValidationError):
            Settings(EXCHANGE_API_KEY="should-not-exist")  # type: ignore[call-arg]
