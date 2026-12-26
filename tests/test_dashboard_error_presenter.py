"""Sanitized error presentation and logging tests (Milestone 8.1)."""

from __future__ import annotations

import logging
from decimal import Decimal
from types import MappingProxyType

from app.analytics.exceptions import AnalyticsDataError, PortfolioNotFoundError
from app.dashboard.config import DashboardConfigError
from app.dashboard.error_presenter import present_error


class _CapturingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_known_error_code_allow_list_and_sanitization() -> None:
    logger = logging.getLogger("test_dash_err_known")
    logger.handlers.clear()
    logger.propagate = False
    handler = _CapturingHandler()
    logger.addHandler(handler)

    exc = AnalyticsDataError(
        "FILL_LEDGER_MISMATCH: raw internal msg with sensitive detail",
        details={
            "fill_ids": ["fill-1", "fill-2"],
            "fee_amount": Decimal("0.001"),
            "api_key": "SHOULD_NOT_LEAK",
            "secret_note": "TOP_SECRET",
            "unknown_field": "DROP_ME",
            "expected": {
                "currency": "BTC",
                "token": "NESTED_SECRET",
            },
        },
    )

    presented = present_error(exc, logger=logger)
    assert presented.error_code == "FILL_LEDGER_MISMATCH"
    assert "SHOULD_NOT_LEAK" not in presented.message
    assert "raw internal msg" not in presented.message
    assert isinstance(presented.sanitized_details, MappingProxyType)
    assert dict(presented.sanitized_details) == {
        "fill_ids": ["fill-1", "fill-2"],
        "fee_amount": "0.001",
        "expected": {"currency": "BTC"},
    }

    assert len(handler.records) == 1
    rec = handler.records[0]
    assert rec.exc_info is None
    assert rec.error_code == "FILL_LEDGER_MISMATCH"  # type: ignore[attr-defined]
    assert "token" not in str(rec.error_details)  # type: ignore[attr-defined]
    assert "TOP_SECRET" not in str(rec.error_details)  # type: ignore[attr-defined]


def test_unknown_error_and_config_and_not_found() -> None:
    p_nf = present_error(PortfolioNotFoundError("PORTFOLIO_NOT_FOUND: secret-path"))
    assert p_nf.error_code == "PORTFOLIO_NOT_FOUND"
    assert "secret-path" not in p_nf.message

    p_cfg = present_error(DashboardConfigError("DATABASE_NOT_FOUND: /internal/abs/path.db"))
    assert p_cfg.error_code == "DATABASE_NOT_FOUND"
    assert "/internal/abs/path.db" not in p_cfg.message

    p_unk = present_error(RuntimeError("boom traceback details"))
    assert p_unk.error_code == "UNKNOWN_ERROR"
    assert "traceback" not in p_unk.message.lower()
    assert dict(p_unk.sanitized_details) == {}
