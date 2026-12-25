"""Execution fee calculation for simulated paper-trading fills (Milestone 6.1).

Conventions:
- Reuses ``FeeSchedule`` and ``_validate_fee_rate`` from ``app.risk.fees``.
- Supports ``fee_mode="exchange_configured"`` and ``fee_mode="fixed_rate"``.
- Never silently falls back to zero fees when configuration is missing or invalid.
- Applies fees strictly once per fill using finite ``Decimal`` arithmetic.
- Follows the repository's output-asset spot taker-fee convention:
  - ``buy`` on ``BASE/QUOTE``: fee is charged in ``BASE`` on ``filled_quantity``.
  - ``sell`` on ``BASE/QUOTE``: fee is charged in ``QUOTE`` on ``filled_quantity * fill_price``.
"""

from __future__ import annotations

from decimal import Decimal

from app.risk.fees import FeeSchedule, _validate_fee_rate
from app.risk.policy import _to_finite_decimal
from app.trading.config import FeeMode
from app.trading.exceptions import ExecutionValidationError
from app.trading.models import OrderSide


def parse_spot_symbol(symbol: str) -> tuple[str, str]:
    """Parse and validate a ``BASE/QUOTE`` spot symbol."""
    if not isinstance(symbol, str):
        raise ExecutionValidationError(f"Symbol must be a string, got {type(symbol).__name__}.")
    cleaned = symbol.strip().upper()
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ExecutionValidationError(
            f"Cannot determine base/quote currencies from symbol '{symbol}'."
        )
    return parts[0].strip(), parts[1].strip()


class ExecutionFeeCalculator:
    """Deterministic taker-fee calculator for simulated spot market fills."""

    def __init__(
        self,
        fee_mode: FeeMode,
        *,
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate: Decimal | None = None,
    ) -> None:
        if fee_mode not in ("exchange_configured", "fixed_rate"):
            raise ExecutionValidationError(f"Unsupported fee_mode '{fee_mode}'.")

        self._fee_mode: FeeMode = fee_mode
        self._fee_schedule = fee_schedule
        self._fixed_fee_rate: Decimal | None = None

        if fee_mode == "exchange_configured":
            if fee_schedule is None:
                raise ExecutionValidationError(
                    "fee_mode='exchange_configured' requires an explicit FeeSchedule."
                )
        elif fee_mode == "fixed_rate":
            if fixed_fee_rate is None:
                raise ExecutionValidationError(
                    "fee_mode='fixed_rate' requires an explicit fixed_fee_rate."
                )
            dec = _to_finite_decimal(fixed_fee_rate, "fixed_fee_rate")
            try:
                self._fixed_fee_rate = _validate_fee_rate(dec, "fixed_fee_rate")
            except ValueError as exc:
                raise ExecutionValidationError(str(exc)) from exc

    @property
    def fee_mode(self) -> FeeMode:
        return self._fee_mode

    def resolve_fee_rate(self, exchange_id: str) -> Decimal:
        """Resolve the validated taker fee fraction for ``exchange_id``."""
        key = exchange_id.strip().lower()
        if not key:
            raise ExecutionValidationError("exchange_id cannot be empty for fee lookup.")

        if self._fee_mode == "fixed_rate":
            assert self._fixed_fee_rate is not None
            return self._fixed_fee_rate

        assert self._fee_schedule is not None
        try:
            rate = self._fee_schedule.get_taker_fee(key)
        except KeyError as exc:
            raise ExecutionValidationError(
                f"MISSING_FEE_CONFIGURATION: no taker fee configured for exchange '{key}'."
            ) from exc

        try:
            return _validate_fee_rate(rate, f"taker fee for '{key}'")
        except ValueError as exc:
            raise ExecutionValidationError(str(exc)) from exc

    def resolve_fee_currency(self, symbol: str, side: OrderSide) -> str:
        """Determine the output-asset fee currency for a spot market fill."""
        base, quote = parse_spot_symbol(symbol)
        if side == "buy":
            return base
        if side == "sell":
            return quote
        raise ExecutionValidationError(f"Unsupported order side '{side}'.")

    def calculate_fill_fee(
        self,
        *,
        exchange_id: str,
        symbol: str,
        side: OrderSide,
        filled_quantity: Decimal,
        fill_price: Decimal,
    ) -> tuple[Decimal, str]:
        """Calculate ``(fee_amount, fee_currency)`` once for a single fill."""
        qty = _to_finite_decimal(filled_quantity, "filled_quantity")
        price = _to_finite_decimal(fill_price, "fill_price")
        if qty <= Decimal("0"):
            raise ExecutionValidationError(f"filled_quantity must be > 0, got {qty}.")
        if price <= Decimal("0"):
            raise ExecutionValidationError(f"fill_price must be > 0, got {price}.")

        rate = self.resolve_fee_rate(exchange_id)
        fee_currency = self.resolve_fee_currency(symbol, side)

        output_amount = qty if side == "buy" else qty * price
        fee_amount = output_amount * rate
        if not fee_amount.is_finite() or fee_amount < Decimal("0"):
            raise ExecutionValidationError(
                f"Computed fee_amount is invalid: {fee_amount}."
            )
        return fee_amount, fee_currency
