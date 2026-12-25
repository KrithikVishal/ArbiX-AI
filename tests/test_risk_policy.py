"""Unit tests for RiskPolicy and RiskContext validation."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.risk.models import RiskAssessment, RiskContext
from app.risk.policy import RiskPolicy


class TestRiskPolicy:
    def test_valid_policy_normalizes_currency_and_uses_decimal(self) -> None:
        policy = RiskPolicy(
            currency="usdt",
            max_trade_notional="1000",
            max_daily_loss="50",
            max_open_exposure="2000",
            min_net_profit="1.50",
            min_net_return_percent="0.30",
        )
        assert policy.currency == "USDT"
        assert policy.max_trade_notional == Decimal("1000")
        assert policy.max_daily_loss == Decimal("50")
        assert policy.max_open_exposure == Decimal("2000")
        assert policy.min_net_profit == Decimal("1.50")
        assert policy.min_net_return_percent == Decimal("0.30")

    def test_missing_required_limits_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RiskPolicy(max_trade_notional=Decimal("1000"))  # type: ignore[call-arg]

    def test_immutability_and_extra_fields_forbidden(self) -> None:
        policy = RiskPolicy(
            max_trade_notional=Decimal("1000"),
            max_daily_loss=Decimal("50"),
            max_open_exposure=Decimal("2000"),
            min_net_profit=Decimal("1"),
            min_net_return_percent=Decimal("0.30"),
        )
        with pytest.raises(ValidationError):
            policy.max_trade_notional = Decimal("5000")  # type: ignore[misc]
        with pytest.raises(ValidationError):
            RiskPolicy(
                max_trade_notional=Decimal("1000"),
                max_daily_loss=Decimal("50"),
                max_open_exposure=Decimal("2000"),
                min_net_profit=Decimal("1"),
                min_net_return_percent=Decimal("0.30"),
                allow_live_trading=True,  # type: ignore[call-arg]
            )

    @pytest.mark.parametrize("bad", [0, -1, "-0.01", "NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_invalid_max_trade_notional(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            RiskPolicy(
                max_trade_notional=bad,  # type: ignore[arg-type]
                max_daily_loss=Decimal("50"),
                max_open_exposure=Decimal("2000"),
                min_net_profit=Decimal("1"),
                min_net_return_percent=Decimal("0.30"),
            )

    @pytest.mark.parametrize("field", ["max_daily_loss", "max_open_exposure", "min_net_profit"])
    @pytest.mark.parametrize("bad", [-1, "-0.01", "NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_negative_nan_inf_monetary_limits(self, field: str, bad: object) -> None:
        kwargs: dict[str, object] = {
            "max_trade_notional": Decimal("1000"),
            "max_daily_loss": Decimal("50"),
            "max_open_exposure": Decimal("2000"),
            "min_net_profit": Decimal("1"),
            "min_net_return_percent": Decimal("0.30"),
        }
        kwargs[field] = bad
        with pytest.raises(ValidationError):
            RiskPolicy(**kwargs)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_pct", [-0.01, 100.01, "NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_invalid_min_net_return_percent(self, bad_pct: object) -> None:
        with pytest.raises(ValidationError):
            RiskPolicy(
                max_trade_notional=Decimal("1000"),
                max_daily_loss=Decimal("50"),
                max_open_exposure=Decimal("2000"),
                min_net_profit=Decimal("1"),
                min_net_return_percent=bad_pct,  # type: ignore[arg-type]
            )


class TestRiskContextAndAssessment:
    def test_valid_context_allows_negative_daily_pnl_for_losses(self) -> None:
        ctx = RiskContext(currency="usdt", daily_pnl="-25.50", open_exposure="500")
        assert ctx.currency == "USDT"
        assert ctx.daily_pnl == Decimal("-25.50")
        assert ctx.open_exposure == Decimal("500")

    @pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", True, None])
    def test_rejects_non_finite_daily_pnl(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            RiskContext(daily_pnl=bad, open_exposure=Decimal("0"))  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", [-1, "NaN", "Infinity", True, None])
    def test_rejects_invalid_open_exposure(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            RiskContext(daily_pnl=Decimal("0"), open_exposure=bad)  # type: ignore[arg-type]

    def test_assessment_status_consistency_enforced(self) -> None:
        with pytest.raises(ValidationError, match="Inconsistent RiskAssessment"):
            RiskAssessment(approved=True, risk_status="rejected", currency="USDT")
        with pytest.raises(ValidationError, match="at least one rejection reason"):
            RiskAssessment(approved=False, risk_status="rejected", currency="USDT")
