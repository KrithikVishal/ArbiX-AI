"""Deterministic order-book matching and liquidity ledger (Milestone 6.1).

Conventions:
- Strictly offline, deterministic, and ``Decimal``-only (never binary floats).
- Input ``OrderBookSnapshot`` instances are never mutated.
- Each simulation constructs an independent ``LiquidityLedger`` so multiple
  orders against the same ``(exchange, symbol)`` share consumed liquidity while
  separate simulations remain completely isolated.
- Validation and constraint checks (partial-fill policy, slippage limit, fee
  configuration) run before committing any liquidity consumption.
- Slippage is measured against the top-of-book executable reference price
  (best ask for buys, best bid for sells) at the start of matching the order:
    - buy:  ``((vwap - ref_price) / ref_price) * 100``
    - sell: ``((ref_price - vwap) / ref_price) * 100``
- In ``fixed_adverse_slippage`` mode, adverse slippage is applied exactly once
  per fill price (buys move up, sells move down; prices never improve).
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from app.data.models import OrderBookSnapshot, _normalize_utc_timestamp
from app.data.validator import MarketDataValidator
from app.risk.policy import _to_finite_decimal
from app.trading.config import PaperTradingConfig
from app.trading.exceptions import ExecutionValidationError
from app.trading.fees import ExecutionFeeCalculator
from app.trading.models import PaperFill, PaperOrder


def _book_key(exchange: str, symbol: str) -> tuple[str, str]:
    ex = exchange.strip().lower()
    sym = symbol.strip().upper()
    if not ex or not sym:
        raise ExecutionValidationError("Order book exchange and symbol cannot be empty.")
    return ex, sym


class OrderMatchResult(BaseModel):
    """Immutable result of matching a single ``PaperOrder`` against a ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order: PaperOrder
    fills: tuple[PaperFill, ...] = ()
    filled_quantity: Decimal
    remaining_quantity: Decimal
    reference_price: Decimal | None = None
    volume_weighted_avg_price: Decimal | None = None
    slippage_percent: Decimal | None = None
    failure_reason: str | None = None


class LiquidityLedger:
    """In-memory mutable liquidity tracker cloned from validated snapshots."""

    def __init__(
        self,
        order_books: Sequence[OrderBookSnapshot] | Mapping[tuple[str, str], OrderBookSnapshot],
        *,
        validator: MarketDataValidator,
        now: datetime,
    ) -> None:
        ref_now = _normalize_utc_timestamp(now)
        self._bids: dict[tuple[str, str], list[list[Decimal]]] = {}
        self._asks: dict[tuple[str, str], list[list[Decimal]]] = {}

        if isinstance(order_books, Mapping):
            items = list(order_books.items())
            for raw_key, book in items:
                if not isinstance(book, OrderBookSnapshot):
                    raise ExecutionValidationError(
                        f"Expected OrderBookSnapshot, got {type(book).__name__}."
                    )
                if not isinstance(raw_key, tuple) or len(raw_key) != 2:
                    raise ExecutionValidationError(
                        f"Order book mapping key must be (exchange, symbol), got {raw_key!r}."
                    )
                expected_key = _book_key(str(raw_key[0]), str(raw_key[1]))
                actual_key = _book_key(book.exchange, book.symbol)
                if expected_key != actual_key:
                    raise ExecutionValidationError(
                        f"SYMBOL_OR_EXCHANGE_MISMATCH: mapping key {expected_key} "
                        f"does not match snapshot identity {actual_key}."
                    )
                self._add_book(book, validator=validator, now=ref_now)
        elif isinstance(order_books, Sequence) and not isinstance(order_books, (str, bytes)):
            for book in order_books:
                if not isinstance(book, OrderBookSnapshot):
                    raise ExecutionValidationError(
                        f"Expected OrderBookSnapshot, got {type(book).__name__}."
                    )
                self._add_book(book, validator=validator, now=ref_now)
        else:
            raise ExecutionValidationError(
                "order_books must be a sequence or mapping of OrderBookSnapshot."
            )

    def _add_book(
        self,
        book: OrderBookSnapshot,
        *,
        validator: MarketDataValidator,
        now: datetime,
    ) -> None:
        key = _book_key(book.exchange, book.symbol)
        if key in self._bids or key in self._asks:
            raise ExecutionValidationError(
                f"DUPLICATE_ORDER_BOOK: duplicate snapshot for {key[0]} {key[1]}."
            )

        validation = validator.validate_order_book(book, now=now)
        if not validation.is_valid:
            summary = "; ".join(validation.error_messages)
            raise ExecutionValidationError(
                f"INVALID_ORDER_BOOK ({key[0]} {key[1]}): {summary}"
            )

        bid_levels: list[list[Decimal]] = []
        for level in book.bids:
            if not level.price.is_finite() or level.price <= Decimal("0"):
                raise ExecutionValidationError(f"Invalid bid price {level.price} for {key}.")
            if not level.quantity.is_finite() or level.quantity < Decimal("0"):
                raise ExecutionValidationError(f"Invalid bid quantity {level.quantity} for {key}.")
            bid_levels.append([level.price, level.quantity])

        ask_levels: list[list[Decimal]] = []
        for level in book.asks:
            if not level.price.is_finite() or level.price <= Decimal("0"):
                raise ExecutionValidationError(f"Invalid ask price {level.price} for {key}.")
            if not level.quantity.is_finite() or level.quantity < Decimal("0"):
                raise ExecutionValidationError(f"Invalid ask quantity {level.quantity} for {key}.")
            ask_levels.append([level.price, level.quantity])

        bid_levels.sort(key=lambda item: item[0], reverse=True)
        ask_levels.sort(key=lambda item: item[0])

        self._bids[key] = bid_levels
        self._asks[key] = ask_levels

    def has_book(self, exchange: str, symbol: str) -> bool:
        return _book_key(exchange, symbol) in self._bids

    def get_side_snapshot(self, exchange: str, symbol: str, side: str) -> list[list[Decimal]]:
        """Return a deep copy of remaining levels for the executable side."""
        key = _book_key(exchange, symbol)
        if key not in self._bids:
            raise ExecutionValidationError(
                f"MISSING_ORDER_BOOK: no validated snapshot for {key[0]} {key[1]}."
            )
        source = self._asks[key] if side == "buy" else self._bids[key]
        return [[lvl[0], lvl[1]] for lvl in source]

    def commit_side_consumption(
        self,
        exchange: str,
        symbol: str,
        side: str,
        consumed_by_index: Sequence[tuple[int, Decimal]],
    ) -> None:
        """Apply validated quantity decrements, refusing negative remaining liquidity."""
        key = _book_key(exchange, symbol)
        target = self._asks[key] if side == "buy" else self._bids[key]
        for idx, consumed in consumed_by_index:
            if consumed < Decimal("0"):
                raise ExecutionValidationError("Consumed liquidity cannot be negative.")
            remaining = target[idx][1] - consumed
            if remaining < Decimal("0"):
                raise ExecutionValidationError(
                    f"Negative remaining liquidity detected for {key[0]} {key[1]} at index {idx}."
                )
            target[idx][1] = remaining


class OrderBookMatcher:
    """Matches market ``PaperOrder`` instances deterministically against a ledger."""

    def __init__(
        self,
        config: PaperTradingConfig,
        fee_calculator: ExecutionFeeCalculator,
        *,
        fixed_adverse_slippage_percent: Decimal | None = None,
    ) -> None:
        self._config = config
        self._fee_calculator = fee_calculator

        slippage_pct: Decimal | None = (
            fixed_adverse_slippage_percent
            if fixed_adverse_slippage_percent is not None
            else config.fixed_adverse_slippage_percent
        )
        if config.slippage_mode == "fixed_adverse_slippage":
            if slippage_pct is None:
                raise ExecutionValidationError(
                    "slippage_mode='fixed_adverse_slippage' requires an explicit "
                    "fixed_adverse_slippage_percent."
                )
            dec = _to_finite_decimal(slippage_pct, "fixed_adverse_slippage_percent")
            if dec < Decimal("0") or dec > Decimal("100"):
                raise ExecutionValidationError(
                    f"fixed_adverse_slippage_percent must be in [0, 100], got {dec}."
                )
            self._adverse_slippage_percent: Decimal | None = dec
        else:
            self._adverse_slippage_percent = None

    def _apply_adverse_slippage(self, price: Decimal, side: str) -> Decimal:
        if self._config.slippage_mode == "order_book_only":
            return price
        assert self._adverse_slippage_percent is not None
        factor = self._adverse_slippage_percent / Decimal("100")
        adjusted = price * (Decimal("1") + factor) if side == "buy" else price * (Decimal("1") - factor)
        if not adjusted.is_finite() or adjusted <= Decimal("0"):
            raise ExecutionValidationError(
                f"INVALID_SLIPPAGE_PRICE: adverse slippage produced invalid price {adjusted} "
                f"from level price {price} ({side})."
            )
        return adjusted

    def _reject(
        self,
        order: PaperOrder,
        executed_at: datetime,
        reason: str,
    ) -> OrderMatchResult:
        rejected_order = order.model_copy(
            update={"status": "rejected", "updated_at": executed_at}
        )
        return OrderMatchResult(
            order=rejected_order,
            fills=(),
            filled_quantity=Decimal("0"),
            remaining_quantity=order.requested_quantity,
            failure_reason=reason,
        )

    def match_order(
        self,
        order: PaperOrder,
        ledger: LiquidityLedger,
        *,
        executed_at: datetime,
        fill_id_prefix: str | None = None,
    ) -> OrderMatchResult:
        """Simulate executing ``order`` against ``ledger`` without mutating inputs."""
        exec_ts = _normalize_utc_timestamp(executed_at)
        if exec_ts < order.created_at:
            raise ExecutionValidationError(
                f"executed_at ({exec_ts.isoformat()}) cannot precede order "
                f"'{order.order_id}' created_at ({order.created_at.isoformat()})."
            )

        if not ledger.has_book(order.exchange_id, order.symbol):
            return self._reject(
                order,
                exec_ts,
                f"MISSING_ORDER_BOOK: no snapshot for {order.exchange_id} {order.symbol}.",
            )

        # Read-only copy of the executable side so rejections never consume liquidity.
        levels = ledger.get_side_snapshot(order.exchange_id, order.symbol, order.side)
        executable_levels = [
            (idx, price, qty) for idx, (price, qty) in enumerate(levels) if qty > Decimal("0")
        ]
        if not executable_levels:
            return self._reject(
                order,
                exec_ts,
                f"INSUFFICIENT_LIQUIDITY: no remaining {order.side} liquidity for "
                f"{order.exchange_id} {order.symbol}.",
            )

        # Validate fee configuration before committing any liquidity.
        try:
            self._fee_calculator.resolve_fee_rate(order.exchange_id)
            self._fee_calculator.resolve_fee_currency(order.symbol, order.side)
        except ExecutionValidationError as exc:
            return self._reject(order, exec_ts, str(exc))

        reference_price = executable_levels[0][1]
        remaining = order.requested_quantity
        planned_fills: list[tuple[int, Decimal, Decimal]] = []  # (level_idx, qty, exec_price)

        for idx, level_price, avail_qty in executable_levels:
            if remaining <= Decimal("0"):
                break
            take_qty = avail_qty if avail_qty < remaining else remaining
            try:
                exec_price = self._apply_adverse_slippage(level_price, order.side)
            except ExecutionValidationError as exc:
                return self._reject(order, exec_ts, str(exc))
            planned_fills.append((idx, take_qty, exec_price))
            remaining -= take_qty

        total_filled = order.requested_quantity - remaining
        if total_filled <= Decimal("0"):
            return self._reject(
                order,
                exec_ts,
                f"INSUFFICIENT_LIQUIDITY: zero fillable quantity for {order.exchange_id} {order.symbol}.",
            )

        if remaining > Decimal("0") and not self._config.allow_partial_fills:
            return self._reject(
                order,
                exec_ts,
                f"INSUFFICIENT_LIQUIDITY: requested {order.requested_quantity} exceeds "
                f"available {total_filled} and partial fills are disabled.",
            )

        total_notional = sum(
            (qty * price for _, qty, price in planned_fills), Decimal("0")
        )
        vwap = total_notional / total_filled
        slippage_pct = (
            ((vwap - reference_price) / reference_price) * Decimal("100")
            if order.side == "buy"
            else ((reference_price - vwap) / reference_price) * Decimal("100")
        )
        if slippage_pct > self._config.max_execution_slippage_percent:
            return self._reject(
                order,
                exec_ts,
                f"SLIPPAGE_LIMIT_EXCEEDED: execution slippage {slippage_pct:.6f}% "
                f"exceeds max {self._config.max_execution_slippage_percent}%.",
            )

        prefix = fill_id_prefix or f"{order.order_id}-fill"
        fills: list[PaperFill] = []
        consumption: list[tuple[int, Decimal]] = []

        for fill_num, (idx, take_qty, exec_price) in enumerate(planned_fills, start=1):
            fee_amount, fee_currency = self._fee_calculator.calculate_fill_fee(
                exchange_id=order.exchange_id,
                symbol=order.symbol,
                side=order.side,
                filled_quantity=take_qty,
                fill_price=exec_price,
            )
            fills.append(
                PaperFill(
                    fill_id=f"{prefix}-{fill_num}",
                    order_id=order.order_id,
                    exchange_id=order.exchange_id,
                    symbol=order.symbol,
                    side=order.side,
                    filled_quantity=take_qty,
                    fill_price=exec_price,
                    fee_amount=fee_amount,
                    fee_currency=fee_currency,
                    filled_at=exec_ts,
                )
            )
            consumption.append((idx, take_qty))

        # All validations passed — commit liquidity consumption atomically.
        ledger.commit_side_consumption(
            order.exchange_id, order.symbol, order.side, consumption
        )

        new_status = "filled" if remaining == Decimal("0") else "partially_filled"
        updated_order = order.model_copy(
            update={"status": new_status, "updated_at": exec_ts}
        )
        return OrderMatchResult(
            order=updated_order,
            fills=tuple(fills),
            filled_quantity=total_filled,
            remaining_quantity=remaining,
            reference_price=reference_price,
            volume_weighted_avg_price=vwap,
            slippage_percent=slippage_pct,
            failure_reason=None,
        )
