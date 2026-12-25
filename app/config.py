"""Validated application configuration for ArbiX AI.

Paper trading is strictly enforced. Any attempt to configure live trading
is rejected during validation.
"""

from __future__ import annotations

import os
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

EnvironmentType = Literal["development", "testing", "staging", "production"]
TradingMode = Literal["paper"]

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_PATH = _PROJECT_ROOT / ".env"

_CONFIG_KEYS = (
    "APP_NAME",
    "ENVIRONMENT",
    "TRADING_MODE",
    "INITIAL_BALANCE_INR",
    "DATABASE_URL",
    "ENABLE_AI_ANALYST",
    "MIN_PROFIT_PERCENT",
    "MAX_TRADE_PERCENT",
    "MAX_DAILY_LOSS_PERCENT",
    "MAX_MARKET_DATA_AGE_SECONDS",
)


def _parse_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without external dependencies."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in ("'", '"')
        ):
            value = value[1:-1]
        values[key] = value

    return values


class Settings(BaseModel):
    """Immutable, validated configuration for ArbiX AI."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    APP_NAME: str = Field(default="ArbiX AI", min_length=1, max_length=100)
    ENVIRONMENT: EnvironmentType = Field(default="development")
    TRADING_MODE: TradingMode = Field(default="paper")
    INITIAL_BALANCE_INR: Decimal = Field(
        default=Decimal("2000"),
        gt=Decimal("0"),
        description="Initial virtual paper-trading portfolio balance in INR.",
    )
    DATABASE_URL: str = Field(
        default="sqlite:///data/arbix_ai.db",
        min_length=1,
        description="SQLAlchemy-compatible database connection URL.",
    )
    ENABLE_AI_ANALYST: bool = Field(
        default=False,
        description="Optional AI analyst feature flag (disabled by default).",
    )
    MIN_PROFIT_PERCENT: Decimal = Field(
        default=Decimal("0.30"),
        gt=Decimal("0"),
        le=Decimal("100"),
        description="Minimum expected net profit percentage threshold.",
    )
    MAX_TRADE_PERCENT: Decimal = Field(
        default=Decimal("10.0"),
        gt=Decimal("0"),
        le=Decimal("100"),
        description="Maximum portfolio percentage allocated per simulated trade.",
    )
    MAX_DAILY_LOSS_PERCENT: Decimal = Field(
        default=Decimal("2.0"),
        gt=Decimal("0"),
        le=Decimal("100"),
        description="Maximum daily simulated drawdown percentage before halting.",
    )
    MAX_MARKET_DATA_AGE_SECONDS: int = Field(
        default=15,
        gt=0,
        le=3600,
        description="Maximum acceptable age of market data snapshots in seconds.",
    )

    @field_validator("TRADING_MODE", mode="before")
    @classmethod
    def enforce_paper_trading_only(cls, value: object) -> str:
        """Reject any trading mode other than 'paper'."""
        if not isinstance(value, str):
            raise ValueError("TRADING_MODE must be a string equal to 'paper'.")
        normalized = value.strip().lower()
        if normalized != "paper":
            raise ValueError(
                f"Unsupported TRADING_MODE '{value}'. "
                "ArbiX AI is strictly PAPER TRADING ONLY; only 'paper' is allowed."
            )
        return normalized

    @field_validator("ENVIRONMENT", mode="before")
    @classmethod
    def normalize_environment(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        if "://" not in value:
            raise ValueError(
                "DATABASE_URL must include a scheme (e.g., 'sqlite:///data/arbix_ai.db')."
            )
        return value

    @field_validator("ENABLE_AI_ANALYST", mode="before")
    @classmethod
    def parse_bool_flag(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in ("true", "1", "yes", "on"):
                return True
            if normalized in ("false", "0", "no", "off"):
                return False
        return value

    @classmethod
    def from_env(
        cls,
        env_file: Path | str | None = _DEFAULT_ENV_PATH,
        overrides: Mapping[str, object] | None = None,
    ) -> "Settings":
        """Build validated settings from .env file, process env, and overrides.

        Precedence (highest to lowest):
        1. Explicit ``overrides``
        2. Process environment variables (``os.environ``)
        3. ``.env`` file (if present)
        4. Model defaults
        """
        raw: dict[str, object] = {}

        if env_file is not None:
            file_values = _parse_dotenv_file(Path(env_file))
            for key in _CONFIG_KEYS:
                if key in file_values:
                    raw[key] = file_values[key]

        for key in _CONFIG_KEYS:
            if key in os.environ:
                raw[key] = os.environ[key]

        if overrides:
            for key, value in overrides.items():
                raw[key] = value

        return cls(**raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached validated application settings."""
    return Settings.from_env()
