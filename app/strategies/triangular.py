"""Depth-aware triangular arbitrage detection engine for ArbiX AI.

Business logic is strictly deterministic, Decimal-based, and independent of CCXT.
Never uses last-traded prices to detect profitability; every conversion leg walks
real order-book levels on the correct side of the book:
- ``BASE -> QUOTE`` (``sell_base``): executes against **bids** (descending price).
- ``QUOTE -> BASE`` (``buy_base``): executes against **asks** (ascending price).

Accounting rules (Milestone 3.1):
- Tracks requested vs executed input/notional amounts and residual unspent input.
- On buy-side precision rounding, re-walks asks for the exact rounded base
  quantity so unspent quote is retained as residual balance instead of discarded.
- Distinguishes mathematical profitability, market-constraint verification, and
  overall execution eligibility.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Mapping, Sequence

from app.data.collector import CollectionSnapshot
from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.data.validator import MarketDataValidator
from app.risk.fees import FeeSchedule, apply_output_fee
from app.strategies.cycle_finder import (
    ConversionDirection,
    TriangularCycle,
    find_triangular_cycles,
)
from app.strategies.opportunity import (
    ConstraintCheckStatus,
    ConversionLegResult,
    ExecutionEligibility,
    MarketConstraints,
    ResidualBalance,
    TriangularOpportunity,
    ValuationStatus,
)


class ConversionError(ValueError):
    """Raised when a single order-book conversion cannot be executed safely."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


class _LiquidityLedger:
    """Tracks remaining bid/ask liquidity per symbol for a single evaluation.

    Initializes independent mutable Decimal copies from validated
    ``OrderBookSnapshot`` objects so original snapshots are never mutated.
    """

    def __init__(self, initial_books: Mapping[str, OrderBookSnapshot] | None = None) -> None:
        self._bids: dict[str, list[OrderBookLevel]] = {}
        self._asks: dict[str, list[OrderBookLevel]] = {}
        if initial_books:
            for symbol, book in initial_books.items():
                self.register(symbol, book)

    def register(self, symbol: str, book: OrderBookSnapshot) -> str:
        key = symbol.strip().upper()
        if key not in self._bids:
            self._bids[key] = sorted(
                (OrderBookLevel(price=lvl.price, quantity=lvl.quantity) for lvl in book.bids),
                key=lambda lvl: lvl.price,
                reverse=True,
            )
        if key not in self._asks:
            self._asks[key] = sorted(
                (OrderBookLevel(price=lvl.price, quantity=lvl.quantity) for lvl in book.asks),
                key=lambda lvl: lvl.price,
            )
        return key

    def get_bids(self, symbol: str, book: OrderBookSnapshot) -> list[OrderBookLevel]:
        key = self.register(symbol, book)
        return list(self._bids[key])

    def get_asks(self, symbol: str, book: OrderBookSnapshot) -> list[OrderBookLevel]:
        key = self.register(symbol, book)
        return list(self._asks[key])

    def set_bids(self, symbol: str, levels: Sequence[OrderBookLevel]) -> None:
        key = symbol.strip().upper()
        self._bids[key] = list(levels)

    def set_asks(self, symbol: str, levels: Sequence[OrderBookLevel]) -> None:
        key = symbol.strip().upper()
        self._asks[key] = list(levels)


def _round_down_amount(
    value: Decimal,
    precision: Decimal | int,
    mode: str | None,
) -> Decimal:
    """Round ``value`` down according to an explicit precision mode.

    Supported modes:
    - ``"decimal_places"``: ``precision`` is a non-negative integer count of decimals.
    - ``"tick_size"``: ``precision`` is a positive Decimal step size.
    """
    if mode == "decimal_places":
        dec_p = Decimal(str(precision))
        if not dec_p.is_finite() or dec_p < Decimal("0") or dec_p != dec_p.to_integral_value():
            raise ConversionError(
                "UNSUPPORTED_PRECISION_MODE",
                f"Invalid decimal_places precision value: {precision!r}.",
            )
        decimals = int(dec_p)
        quant = Decimal("1") if decimals == 0 else Decimal("1").scaleb(-decimals)
        return value.quantize(quant, rounding=ROUND_DOWN)

    if mode == "tick_size":
        step = precision if isinstance(precision, Decimal) else Decimal(str(precision))
        if not step.is_finite() or step <= Decimal("0"):
            raise ConversionError(
                "UNSUPPORTED_PRECISION_MODE",
                f"Invalid tick_size precision value: {precision!r}.",
            )
        # Exact Decimal floor division avoids float drift.
        steps = (value / step).to_integral_value(rounding=ROUND_DOWN)
        return steps * step

    raise ConversionError(
        "UNSUPPORTED_PRECISION_MODE",
        f"Unsupported or ambiguous precision mode: {mode!r}.",
    )


def _walk_bids_sell_base(
    levels: Sequence[OrderBookLevel],
    base_to_sell: Decimal,
) -> tuple[Decimal, Decimal, int]:
    """Consume bid levels (descending) to sell ``base_to_sell`` for QUOTE.

    Returns ``(quote_received, base_consumed, levels_consumed)``.
    """
    if not levels:
        raise ConversionError("EMPTY_ORDER_BOOK", "Order book bids side is empty.")

    sorted_bids = sorted(levels, key=lambda lvl: lvl.price, reverse=True)
    remaining_base = base_to_sell
    quote_received = Decimal("0")
    base_consumed = Decimal("0")
    levels_consumed = 0

    for level in sorted_bids:
        if level.price <= Decimal("0") or level.quantity < Decimal("0"):
            raise ConversionError(
                "INVALID_ORDER_BOOK_LEVEL",
                f"Invalid bid level: price={level.price}, quantity={level.quantity}.",
            )
        if level.quantity == Decimal("0"):
            continue
        take_base = min(remaining_base, level.quantity)
        quote_received += take_base * level.price
        base_consumed += take_base
        remaining_base -= take_base
        levels_consumed += 1
        if remaining_base == Decimal("0"):
            break

    if remaining_base > Decimal("0"):
        raise ConversionError(
            "INSUFFICIENT_LIQUIDITY",
            f"Insufficient bid liquidity: short by {remaining_base} base units.",
        )

    return quote_received, base_consumed, levels_consumed


def _walk_asks_buy_base(
    levels: Sequence[OrderBookLevel],
    quote_to_spend: Decimal,
) -> tuple[Decimal, Decimal, int]:
    """Consume ask levels (ascending) to spend ``quote_to_spend`` buying BASE.

    Returns ``(base_received, quote_consumed, levels_consumed)``.
    """
    if not levels:
        raise ConversionError("EMPTY_ORDER_BOOK", "Order book asks side is empty.")

    sorted_asks = sorted(levels, key=lambda lvl: lvl.price)
    remaining_quote = quote_to_spend
    base_received = Decimal("0")
    quote_consumed = Decimal("0")
    levels_consumed = 0

    for level in sorted_asks:
        if level.price <= Decimal("0") or level.quantity < Decimal("0"):
            raise ConversionError(
                "INVALID_ORDER_BOOK_LEVEL",
                f"Invalid ask level: price={level.price}, quantity={level.quantity}.",
            )
        if level.quantity == Decimal("0"):
            continue
        level_quote_capacity = level.price * level.quantity
        if remaining_quote <= level_quote_capacity:
            bought_base = remaining_quote / level.price
            base_received += bought_base
            quote_consumed += remaining_quote
            remaining_quote = Decimal("0")
            levels_consumed += 1
            break

        base_received += level.quantity
        quote_consumed += level_quote_capacity
        remaining_quote -= level_quote_capacity
        levels_consumed += 1

    if remaining_quote > Decimal("0"):
        raise ConversionError(
            "INSUFFICIENT_LIQUIDITY",
            f"Insufficient ask liquidity: short by {remaining_quote} quote units.",
        )

    return base_received, quote_consumed, levels_consumed


def _walk_asks_for_exact_base(
    levels: Sequence[OrderBookLevel],
    target_base: Decimal,
) -> tuple[Decimal, int]:
    """Consume ask levels (ascending) to buy exactly ``target_base`` units.

    Returns ``(exact_quote_cost, levels_consumed)``.
    """
    if not levels:
        raise ConversionError("EMPTY_ORDER_BOOK", "Order book asks side is empty.")

    sorted_asks = sorted(levels, key=lambda lvl: lvl.price)
    remaining_base = target_base
    quote_cost = Decimal("0")
    levels_consumed = 0

    for level in sorted_asks:
        if level.price <= Decimal("0") or level.quantity < Decimal("0"):
            raise ConversionError(
                "INVALID_ORDER_BOOK_LEVEL",
                f"Invalid ask level: price={level.price}, quantity={level.quantity}.",
            )
        if level.quantity == Decimal("0"):
            continue
        take_base = min(remaining_base, level.quantity)
        quote_cost += take_base * level.price
        remaining_base -= take_base
        levels_consumed += 1
        if remaining_base == Decimal("0"):
            break

    if remaining_base > Decimal("0"):
        raise ConversionError(
            "INSUFFICIENT_LIQUIDITY",
            f"Insufficient ask liquidity for exact base quantity {target_base}: "
            f"short by {remaining_base} base units.",
        )

    return quote_cost, levels_consumed


def _consume_bids_sell_base(
    levels: Sequence[OrderBookLevel],
    base_to_sell: Decimal,
) -> tuple[Decimal, Decimal, int, list[OrderBookLevel]]:
    """Consume bid levels (descending) and return updated remaining levels."""
    if not levels:
        raise ConversionError("EMPTY_ORDER_BOOK", "Order book bids side is empty.")

    sorted_bids = sorted(levels, key=lambda lvl: lvl.price, reverse=True)
    remaining_base = base_to_sell
    quote_received = Decimal("0")
    base_consumed = Decimal("0")
    levels_consumed = 0
    remaining_levels: list[OrderBookLevel] = []

    for level in sorted_bids:
        if level.price <= Decimal("0") or level.quantity < Decimal("0"):
            raise ConversionError(
                "INVALID_ORDER_BOOK_LEVEL",
                f"Invalid bid level: price={level.price}, quantity={level.quantity}.",
            )
        if remaining_base == Decimal("0") or level.quantity == Decimal("0"):
            if level.quantity > Decimal("0"):
                remaining_levels.append(level)
            continue

        take_base = min(remaining_base, level.quantity)
        quote_received += take_base * level.price
        base_consumed += take_base
        remaining_base -= take_base
        levels_consumed += 1
        leftover = level.quantity - take_base
        if leftover > Decimal("0"):
            remaining_levels.append(OrderBookLevel(price=level.price, quantity=leftover))

    if remaining_base > Decimal("0"):
        raise ConversionError(
            "INSUFFICIENT_LIQUIDITY",
            f"Insufficient bid liquidity: short by {remaining_base} base units.",
        )

    return quote_received, base_consumed, levels_consumed, remaining_levels


def _consume_asks_buy_base(
    levels: Sequence[OrderBookLevel],
    quote_to_spend: Decimal,
) -> tuple[Decimal, Decimal, int, list[OrderBookLevel]]:
    """Consume ask levels (ascending) and return updated remaining levels."""
    if not levels:
        raise ConversionError("EMPTY_ORDER_BOOK", "Order book asks side is empty.")

    sorted_asks = sorted(levels, key=lambda lvl: lvl.price)
    remaining_quote = quote_to_spend
    base_received = Decimal("0")
    quote_consumed = Decimal("0")
    levels_consumed = 0
    remaining_levels: list[OrderBookLevel] = []

    for level in sorted_asks:
        if level.price <= Decimal("0") or level.quantity < Decimal("0"):
            raise ConversionError(
                "INVALID_ORDER_BOOK_LEVEL",
                f"Invalid ask level: price={level.price}, quantity={level.quantity}.",
            )
        if remaining_quote == Decimal("0") or level.quantity == Decimal("0"):
            if level.quantity > Decimal("0"):
                remaining_levels.append(level)
            continue

        level_quote_capacity = level.price * level.quantity
        if remaining_quote <= level_quote_capacity:
            bought_base = remaining_quote / level.price
            base_received += bought_base
            quote_consumed += remaining_quote
            remaining_quote = Decimal("0")
            levels_consumed += 1
            leftover = level.quantity - bought_base
            if leftover > Decimal("0"):
                remaining_levels.append(OrderBookLevel(price=level.price, quantity=leftover))
            continue

        base_received += level.quantity
        quote_consumed += level_quote_capacity
        remaining_quote -= level_quote_capacity
        levels_consumed += 1

    if remaining_quote > Decimal("0"):
        raise ConversionError(
            "INSUFFICIENT_LIQUIDITY",
            f"Insufficient ask liquidity: short by {remaining_quote} quote units.",
        )

    return base_received, quote_consumed, levels_consumed, remaining_levels


def _consume_asks_for_exact_base(
    levels: Sequence[OrderBookLevel],
    target_base: Decimal,
) -> tuple[Decimal, int, list[OrderBookLevel]]:
    """Consume ask levels (ascending) for exact ``target_base`` and return remaining levels."""
    if not levels:
        raise ConversionError("EMPTY_ORDER_BOOK", "Order book asks side is empty.")

    sorted_asks = sorted(levels, key=lambda lvl: lvl.price)
    remaining_base = target_base
    quote_cost = Decimal("0")
    levels_consumed = 0
    remaining_levels: list[OrderBookLevel] = []

    for level in sorted_asks:
        if level.price <= Decimal("0") or level.quantity < Decimal("0"):
            raise ConversionError(
                "INVALID_ORDER_BOOK_LEVEL",
                f"Invalid ask level: price={level.price}, quantity={level.quantity}.",
            )
        if remaining_base == Decimal("0") or level.quantity == Decimal("0"):
            if level.quantity > Decimal("0"):
                remaining_levels.append(level)
            continue

        take_base = min(remaining_base, level.quantity)
        quote_cost += take_base * level.price
        remaining_base -= take_base
        levels_consumed += 1
        leftover = level.quantity - take_base
        if leftover > Decimal("0"):
            remaining_levels.append(OrderBookLevel(price=level.price, quantity=leftover))

    if remaining_base > Decimal("0"):
        raise ConversionError(
            "INSUFFICIENT_LIQUIDITY",
            f"Insufficient ask liquidity for exact base quantity {target_base}: "
            f"short by {remaining_base} base units.",
        )

    return quote_cost, levels_consumed, remaining_levels


def _validate_valuation_book(
    book: OrderBookSnapshot,
    *,
    expected_exchange: str,
    expected_symbol: str,
    validator: MarketDataValidator,
    reference_timestamps: Sequence[datetime],
    max_timestamp_skew_seconds: float,
    now: datetime | None,
) -> str | None:
    """Return an error reason string if ``book`` is unsafe for residual valuation."""
    if book.symbol.strip().upper() != expected_symbol.strip().upper():
        return (
            f"SYMBOL_MISMATCH ({expected_symbol}): valuation book symbol is "
            f"'{book.symbol}', expected '{expected_symbol}'."
        )
    if book.exchange.lower() != expected_exchange.lower():
        return (
            f"WRONG_EXCHANGE ({book.symbol}): valuation book belongs to "
            f"'{book.exchange}', expected '{expected_exchange}'."
        )
    validation = validator.validate_order_book(book, now=now)
    if not validation.is_valid:
        return f"INVALID_VALUATION_BOOK ({book.symbol}): {'; '.join(validation.error_messages)}"
    if reference_timestamps:
        all_ts = (*reference_timestamps, book.timestamp)
        skew = (max(all_ts) - min(all_ts)).total_seconds()
        if skew > max_timestamp_skew_seconds:
            return (
                f"VALUATION_TIMESTAMP_INCONSISTENCY ({book.symbol}): "
                f"spread {skew:.2f}s exceeds max allowed {max_timestamp_skew_seconds:.2f}s."
            )
    return None


def _value_residual_in_start_asset(
    asset: str,
    amount: Decimal,
    start_asset: str,
    *,
    exchange: str,
    order_books: Mapping[str, OrderBookSnapshot],
    validator: MarketDataValidator,
    fee_rate: Decimal = Decimal("0"),
    ledger: _LiquidityLedger | None = None,
    reference_timestamps: Sequence[datetime] = (),
    max_timestamp_skew_seconds: float = 5.0,
    now: datetime | None = None,
) -> tuple[Decimal | None, str | None]:
    """Conservatively value a residual asset in ``start_asset`` using remaining depth.

    Rules:
    - Direct ``ASSET/START``: consume remaining **bids** (descending), then deduct
      ``fee_rate`` from the gross ``START`` received.
    - Inverse ``START/ASSET``: consume remaining **asks** (ascending), then deduct
      ``fee_rate`` from the gross ``START`` received.
    - Validates ``fee_rate`` is finite and in ``[0, 1)``.
    - Validates exact symbol identity, exchange identity, staleness,
      empty/invalid books, and timestamp skew.
    - Rejects valuation if remaining depth cannot satisfy the full residual.

    Returns ``(net_valued_amount_or_none, failure_reason_or_none)``.
    """
    if not isinstance(fee_rate, Decimal):
        raise ValueError(f"fee_rate must be a Decimal, got {type(fee_rate).__name__}.")
    # Eagerly validate fee_rate before any early return or ledger mutation.
    apply_output_fee(Decimal("0"), fee_rate)

    if amount <= Decimal("0"):
        return Decimal("0"), None
    if asset == start_asset:
        return amount, None

    direct_symbol = f"{asset}/{start_asset}"
    inverse_symbol = f"{start_asset}/{asset}"
    reasons: list[str] = []

    direct = order_books.get(direct_symbol)
    if direct is not None:
        invalid_reason = _validate_valuation_book(
            direct,
            expected_exchange=exchange,
            expected_symbol=direct_symbol,
            validator=validator,
            reference_timestamps=reference_timestamps,
            max_timestamp_skew_seconds=max_timestamp_skew_seconds,
            now=now,
        )
        if invalid_reason is not None:
            reasons.append(invalid_reason)
        else:
            bid_levels = ledger.get_bids(direct_symbol, direct) if ledger else direct.bids
            try:
                gross_start, _base_used, _levels, remaining_bids = _consume_bids_sell_base(
                    bid_levels, amount
                )
                net_start, _fee_amount = apply_output_fee(gross_start, fee_rate)
                if ledger is not None:
                    ledger.set_bids(direct_symbol, remaining_bids)
                return net_start, None
            except ConversionError as exc:
                reasons.append(f"{exc.code} ({direct_symbol}): {exc.message}")

    inverse = order_books.get(inverse_symbol)
    if inverse is not None:
        invalid_reason = _validate_valuation_book(
            inverse,
            expected_exchange=exchange,
            expected_symbol=inverse_symbol,
            validator=validator,
            reference_timestamps=reference_timestamps,
            max_timestamp_skew_seconds=max_timestamp_skew_seconds,
            now=now,
        )
        if invalid_reason is not None:
            reasons.append(invalid_reason)
        else:
            ask_levels = ledger.get_asks(inverse_symbol, inverse) if ledger else inverse.asks
            try:
                gross_start, _quote_used, _levels, remaining_asks = _consume_asks_buy_base(
                    ask_levels, amount
                )
                net_start, _fee_amount = apply_output_fee(gross_start, fee_rate)
                if ledger is not None:
                    ledger.set_asks(inverse_symbol, remaining_asks)
                return net_start, None
            except ConversionError as exc:
                reasons.append(f"{exc.code} ({inverse_symbol}): {exc.message}")

    if not reasons:
        return (
            None,
            f"MISSING_VALUATION_BOOK ({asset}): No {direct_symbol} or {inverse_symbol} "
            f"order book available to value residual {amount} {asset}.",
        )
    return None, "; ".join(reasons)


def convert_using_order_book(
    order_book: OrderBookSnapshot,
    *,
    input_asset: str,
    input_amount: Decimal,
    fee_rate: Decimal,
    constraints: MarketConstraints | None = None,
    ledger: _LiquidityLedger | None = None,
) -> ConversionLegResult:
    """Convert ``input_amount`` of ``input_asset`` using full order-book depth.

    Determines direction automatically from ``order_book.symbol`` (``BASE/QUOTE``):
    - ``input_asset == BASE`` -> ``sell_base`` against **bids**
    - ``input_asset == QUOTE`` -> ``buy_base`` against **asks**

    When ``ledger`` is provided, consumes remaining liquidity from the ledger
    and commits decremented levels only after all checks pass. The original
    ``order_book`` snapshot is never mutated.
    """
    if not isinstance(input_amount, Decimal):
        input_amount = Decimal(str(input_amount))
    if not input_amount.is_finite() or input_amount <= Decimal("0"):
        raise ConversionError(
            "INVALID_AMOUNT",
            f"input_amount must be a finite positive Decimal, got {input_amount}.",
        )

    if "/" not in order_book.symbol:
        raise ConversionError(
            "INVALID_SYMBOL",
            f"Order book symbol '{order_book.symbol}' is not in BASE/QUOTE format.",
        )
    symbol_key = order_book.symbol.strip().upper()
    base_asset, quote_asset = symbol_key.split("/", 1)
    asset = input_asset.strip().upper()
    requested_input = input_amount

    has_amount_precision = (
        constraints is not None and constraints.amount_precision is not None
    )

    updated_bids: list[OrderBookLevel] | None = None
    updated_asks: list[OrderBookLevel] | None = None

    if asset == base_asset:
        direction: ConversionDirection = "sell_base"
        output_asset = quote_asset
        executed_input = requested_input

        if has_amount_precision and constraints is not None:
            executed_input = _round_down_amount(
                requested_input,
                constraints.amount_precision,  # type: ignore[arg-type]
                constraints.amount_precision_mode,
            )
            if executed_input <= Decimal("0"):
                raise ConversionError(
                    "PRECISION_ROUNDED_ZERO",
                    f"Input amount {requested_input} {base_asset} rounds down to 0 "
                    f"with {constraints.amount_precision_mode}={constraints.amount_precision}.",
                )

        residual_input = requested_input - executed_input
        bid_levels = ledger.get_bids(symbol_key, order_book) if ledger else order_book.bids
        gross_output_raw, base_consumed, levels_consumed, updated_bids = _consume_bids_sell_base(
            bid_levels, executed_input
        )
        gross_output = gross_output_raw
        quote_consumed = gross_output
        effective_price = gross_output / base_consumed
        requested_notional = requested_input * effective_price
        executed_notional = quote_consumed
    elif asset == quote_asset:
        direction = "buy_base"
        output_asset = base_asset
        requested_notional = requested_input

        ask_levels = ledger.get_asks(symbol_key, order_book) if ledger else order_book.asks
        raw_base_output, raw_quote_consumed, levels_consumed, updated_asks = _consume_asks_buy_base(
            ask_levels, requested_input
        )
        gross_output_raw = raw_base_output
        gross_output = raw_base_output
        executed_input = raw_quote_consumed

        if has_amount_precision and constraints is not None:
            rounded_base = _round_down_amount(
                raw_base_output,
                constraints.amount_precision,  # type: ignore[arg-type]
                constraints.amount_precision_mode,
            )
            if rounded_base <= Decimal("0"):
                raise ConversionError(
                    "PRECISION_ROUNDED_ZERO",
                    f"Output amount {raw_base_output} {base_asset} rounds down to 0 "
                    f"with {constraints.amount_precision_mode}={constraints.amount_precision}.",
                )
            # Re-walk remaining asks for the exact rounded base quantity so leftover
            # quote is accounted for as residual input and depth is counted once.
            exact_quote_cost, levels_consumed, updated_asks = _consume_asks_for_exact_base(
                ask_levels, rounded_base
            )
            gross_output = rounded_base
            executed_input = exact_quote_cost

        residual_input = requested_input - executed_input
        if residual_input < Decimal("0"):
            raise ConversionError(
                "INSUFFICIENT_LIQUIDITY",
                f"Rounded execution cost {executed_input} exceeds requested input {requested_input}.",
            )
        base_consumed = gross_output
        quote_consumed = executed_input
        executed_notional = quote_consumed
        effective_price = quote_consumed / base_consumed
    else:
        raise ConversionError(
            "ASSET_MISMATCH",
            f"Asset '{asset}' does not match trading pair '{order_book.symbol}'.",
        )

    # Enforce exchange market constraints only when metadata is explicitly supplied.
    if constraints is not None and constraints.has_complete_constraints:
        constraints_status: ConstraintCheckStatus = "passed"
    else:
        constraints_status = "unavailable"

    if constraints is not None:
        if constraints.min_amount is not None and base_consumed < constraints.min_amount:
            raise ConversionError(
                "MIN_AMOUNT_VIOLATION",
                f"Base quantity {base_consumed} {base_asset} is below min_amount "
                f"{constraints.min_amount} for {order_book.symbol}.",
            )
        if constraints.min_cost is not None and quote_consumed < constraints.min_cost:
            raise ConversionError(
                "MIN_COST_VIOLATION",
                f"Quote notional {quote_consumed} {quote_asset} is below min_cost "
                f"{constraints.min_cost} for {order_book.symbol}.",
            )

    net_output, fee_amount = apply_output_fee(gross_output, fee_rate)

    # Commit consumed liquidity to the ledger only after all checks succeed.
    if ledger is not None:
        if updated_bids is not None:
            ledger.set_bids(symbol_key, updated_bids)
        if updated_asks is not None:
            ledger.set_asks(symbol_key, updated_asks)

    return ConversionLegResult(
        symbol=order_book.symbol,
        direction=direction,
        input_asset=asset,
        output_asset=output_asset,
        input_amount=executed_input,
        requested_input_amount=requested_input,
        executed_input_amount=executed_input,
        residual_input_amount=residual_input,
        requested_notional=requested_notional,
        executed_notional=executed_notional,
        gross_output_before_rounding=gross_output_raw,
        gross_output_amount=gross_output,
        fee_rate=fee_rate,
        fee_amount=fee_amount,
        fee_asset=output_asset,
        net_output_amount=net_output,
        effective_price=effective_price,
        levels_consumed=levels_consumed,
        base_liquidity_consumed=base_consumed,
        quote_liquidity_consumed=quote_consumed,
        order_book_timestamp=order_book.timestamp,
        constraints_status=constraints_status,
    )


class TriangularArbitrageEngine:
    """Evaluates single-exchange triangular arbitrage cycles on validated order books."""

    def __init__(
        self,
        fee_schedule: FeeSchedule,
        *,
        validator: MarketDataValidator | None = None,
        min_profit_percent: Decimal = Decimal("0.30"),
        max_timestamp_skew_seconds: float = 5.0,
        logger: logging.Logger | None = None,
    ) -> None:
        if not min_profit_percent.is_finite() or min_profit_percent < Decimal("0"):
            raise ValueError("min_profit_percent must be a finite non-negative Decimal.")
        if max_timestamp_skew_seconds < 0:
            raise ValueError("max_timestamp_skew_seconds cannot be negative.")

        self._fee_schedule = fee_schedule
        self._validator = validator or MarketDataValidator()
        self._min_profit_percent = min_profit_percent
        self._max_timestamp_skew_seconds = max_timestamp_skew_seconds
        self._logger = logger or logging.getLogger("arbix_ai.triangular")

    def evaluate_cycle(
        self,
        cycle: TriangularCycle,
        order_books: Mapping[str, OrderBookSnapshot],
        initial_investment: Decimal,
        *,
        constraints_by_symbol: Mapping[str, MarketConstraints] | None = None,
        now: datetime | None = None,
    ) -> TriangularOpportunity:
        """Simulate and score a single triangular arbitrage cycle."""
        detection_ts = now.astimezone(timezone.utc) if now else datetime.now(timezone.utc)
        rejection_reasons: list[str] = []

        if not isinstance(initial_investment, Decimal):
            initial_investment = Decimal(str(initial_investment))
        if not initial_investment.is_finite() or initial_investment <= Decimal("0"):
            return TriangularOpportunity(
                exchange=cycle.exchange,
                cycle=cycle.symbols,
                path=cycle.path,
                start_asset=cycle.start_asset,
                initial_investment=initial_investment,
                detection_timestamp=detection_ts,
                is_mathematically_profitable=False,
                is_profitable=False,
                constraints_status="unavailable",
                execution_eligibility="rejected",
                rejection_reasons=("INVALID_INVESTMENT: Initial investment must be > 0.",),
            )

        try:
            taker_fee = self._fee_schedule.get_taker_fee(cycle.exchange)
        except KeyError as exc:
            return TriangularOpportunity(
                exchange=cycle.exchange,
                cycle=cycle.symbols,
                path=cycle.path,
                start_asset=cycle.start_asset,
                initial_investment=initial_investment,
                detection_timestamp=detection_ts,
                is_mathematically_profitable=False,
                is_profitable=False,
                constraints_status="unavailable",
                execution_eligibility="rejected",
                rejection_reasons=(f"MISSING_FEE_CONFIG: {exc}",),
            )

        normalized_books: dict[str, OrderBookSnapshot] = {
            sym.strip().upper(): book for sym, book in order_books.items()
        }
        normalized_constraints: dict[str, MarketConstraints] = (
            {sym.strip().upper(): c for sym, c in constraints_by_symbol.items()}
            if constraints_by_symbol
            else {}
        )

        # 1. Verify all 3 order books exist, belong to the same exchange, and pass validation.
        cycle_books: list[OrderBookSnapshot] = []
        for leg in cycle.legs:
            book = normalized_books.get(leg.symbol)
            if book is None:
                rejection_reasons.append(f"MISSING_ORDER_BOOK: Missing order book for {leg.symbol}.")
                continue
            if book.symbol.strip().upper() != leg.symbol.strip().upper():
                rejection_reasons.append(
                    f"SYMBOL_MISMATCH: Order book symbol is '{book.symbol}', "
                    f"expected '{leg.symbol}'."
                )
                continue
            if book.exchange.lower() != cycle.exchange.lower():
                rejection_reasons.append(
                    f"EXCHANGE_MISMATCH: Order book for {leg.symbol} belongs to "
                    f"'{book.exchange}', expected '{cycle.exchange}'."
                )
                continue
            validation = self._validator.validate_order_book(book, now=now)
            if not validation.is_valid:
                issues_str = "; ".join(validation.error_messages)
                rejection_reasons.append(f"INVALID_ORDER_BOOK ({leg.symbol}): {issues_str}")
                continue
            cycle_books.append(book)

        timestamps = tuple(book.timestamp for book in cycle_books)
        if rejection_reasons:
            return TriangularOpportunity(
                exchange=cycle.exchange,
                cycle=cycle.symbols,
                path=cycle.path,
                start_asset=cycle.start_asset,
                initial_investment=initial_investment,
                market_data_timestamps=timestamps,
                detection_timestamp=detection_ts,
                is_mathematically_profitable=False,
                is_profitable=False,
                constraints_status="unavailable",
                execution_eligibility="rejected",
                rejection_reasons=tuple(rejection_reasons),
            )

        # 2. Verify timestamps across the three order books are consistent.
        skew_seconds = (max(timestamps) - min(timestamps)).total_seconds()
        if skew_seconds > self._max_timestamp_skew_seconds:
            return TriangularOpportunity(
                exchange=cycle.exchange,
                cycle=cycle.symbols,
                path=cycle.path,
                start_asset=cycle.start_asset,
                initial_investment=initial_investment,
                market_data_timestamps=timestamps,
                detection_timestamp=detection_ts,
                is_mathematically_profitable=False,
                is_profitable=False,
                constraints_status="unavailable",
                execution_eligibility="rejected",
                rejection_reasons=(
                    f"TIMESTAMP_INCONSISTENCY: Order book timestamp spread {skew_seconds:.2f}s "
                    f"exceeds max allowed {self._max_timestamp_skew_seconds:.2f}s.",
                ),
            )

        # 3. Execute the 3 fee-adjusted conversion legs using a shared liquidity ledger.
        fee_ledger = _LiquidityLedger({book.symbol: book for book in cycle_books})
        balances: dict[str, Decimal] = {cycle.start_asset: initial_investment}
        leg_results: list[ConversionLegResult] = []
        leg_statuses: list[ConstraintCheckStatus] = []

        for leg, book in zip(cycle.legs, cycle_books):
            constraints = normalized_constraints.get(leg.symbol)
            available_input = balances.get(leg.input_asset, Decimal("0"))
            try:
                result = convert_using_order_book(
                    book,
                    input_asset=leg.input_asset,
                    input_amount=available_input,
                    fee_rate=taker_fee,
                    constraints=constraints,
                    ledger=fee_ledger,
                )
            except ConversionError as exc:
                status: ConstraintCheckStatus = (
                    "failed"
                    if exc.code
                    in (
                        "MIN_AMOUNT_VIOLATION",
                        "MIN_COST_VIOLATION",
                        "PRECISION_ROUNDED_ZERO",
                        "UNSUPPORTED_PRECISION_MODE",
                    )
                    else "unavailable"
                )
                return TriangularOpportunity(
                    exchange=cycle.exchange,
                    cycle=cycle.symbols,
                    path=cycle.path,
                    start_asset=cycle.start_asset,
                    initial_investment=initial_investment,
                    legs=tuple(leg_results),
                    market_data_timestamps=timestamps,
                    detection_timestamp=detection_ts,
                    is_mathematically_profitable=False,
                    is_profitable=False,
                    constraints_status=status,
                    execution_eligibility="rejected",
                    rejection_reasons=(f"{exc.code} ({leg.symbol}): {exc.message}",),
                )

            # Carry unspent residual in balances[leg.input_asset]; credit net output.
            balances[leg.input_asset] = available_input - result.executed_input_amount
            balances[leg.output_asset] = (
                balances.get(leg.output_asset, Decimal("0")) + result.net_output_amount
            )

            leg_results.append(result)
            leg_statuses.append(result.constraints_status)

        final_start_asset_balance = balances.get(cycle.start_asset, Decimal("0"))

        # Record all non-zero residual balances across the legs.
        residual_balances: list[ResidualBalance] = []
        for leg_res in leg_results:
            if leg_res.residual_input_amount > Decimal("0"):
                residual_balances.append(
                    ResidualBalance(
                        asset=leg_res.input_asset,
                        amount=leg_res.residual_input_amount,
                    )
                )

        # Compute conservative depth-aware total portfolio value using REMAINING fee_ledger depth.
        residual_value_total = Decimal("0")
        valued_residuals_count = 0
        unvalued_residuals: list[ResidualBalance] = []
        valuation_reasons: list[str] = []

        for asset, amount in sorted(balances.items()):
            if asset == cycle.start_asset or amount <= Decimal("0"):
                continue
            valuation, reason = _value_residual_in_start_asset(
                asset,
                amount,
                cycle.start_asset,
                exchange=cycle.exchange,
                order_books=normalized_books,
                validator=self._validator,
                fee_rate=taker_fee,
                ledger=fee_ledger,
                reference_timestamps=timestamps,
                max_timestamp_skew_seconds=self._max_timestamp_skew_seconds,
                now=now,
            )
            if valuation is None:
                unvalued_residuals.append(ResidualBalance(asset=asset, amount=amount))
                if reason:
                    valuation_reasons.append(reason)
            else:
                residual_value_total += valuation
                valued_residuals_count += 1

        if not unvalued_residuals:
            residual_valuation_status: ValuationStatus = "complete"
            total_portfolio_value: Decimal | None = final_start_asset_balance + residual_value_total
        elif valued_residuals_count > 0:
            residual_valuation_status = "partial"
            total_portfolio_value = None
        else:
            residual_valuation_status = "unavailable"
            total_portfolio_value = None

        # 4. Zero-fee reference simulation using its own INDEPENDENT liquidity ledger.
        gross_profit: Decimal | None = None
        total_fees: Decimal | None = None
        if total_portfolio_value is not None:
            try:
                gross_ledger = _LiquidityLedger({book.symbol: book for book in cycle_books})
                gross_balances: dict[str, Decimal] = {cycle.start_asset: initial_investment}
                for leg, book in zip(cycle.legs, cycle_books):
                    constraints = normalized_constraints.get(leg.symbol)
                    gross_input = gross_balances.get(leg.input_asset, Decimal("0"))
                    gross_leg = convert_using_order_book(
                        book,
                        input_asset=leg.input_asset,
                        input_amount=gross_input,
                        fee_rate=Decimal("0"),
                        constraints=constraints,
                        ledger=gross_ledger,
                    )
                    gross_balances[leg.input_asset] = gross_input - gross_leg.executed_input_amount
                    gross_balances[leg.output_asset] = (
                        gross_balances.get(leg.output_asset, Decimal("0"))
                        + gross_leg.net_output_amount
                    )

                gross_total_value = gross_balances.get(cycle.start_asset, Decimal("0"))
                gross_complete = True
                for asset, amount in sorted(gross_balances.items()):
                    if asset == cycle.start_asset or amount <= Decimal("0"):
                        continue
                    val, _reason = _value_residual_in_start_asset(
                        asset,
                        amount,
                        cycle.start_asset,
                        exchange=cycle.exchange,
                        order_books=normalized_books,
                        validator=self._validator,
                        fee_rate=Decimal("0"),
                        ledger=gross_ledger,
                        reference_timestamps=timestamps,
                        max_timestamp_skew_seconds=self._max_timestamp_skew_seconds,
                        now=now,
                    )
                    if val is None:
                        gross_complete = False
                        break
                    gross_total_value += val

                if gross_complete:
                    gross_profit = gross_total_value - initial_investment
                    total_fees = gross_total_value - total_portfolio_value
            except ConversionError:
                gross_profit = None
                total_fees = None

        if all(s == "passed" for s in leg_statuses):
            overall_constraints_status: ConstraintCheckStatus = "passed"
        elif any(s == "failed" for s in leg_statuses):
            overall_constraints_status = "failed"
        else:
            overall_constraints_status = "unavailable"

        net_profit: Decimal | None = None
        net_return_percent: Decimal | None = None

        if residual_valuation_status != "complete" or total_portfolio_value is None:
            is_mathematically_profitable = False
            execution_eligibility: ExecutionEligibility = "rejected"
            rejection_reasons.append(
                f"RESIDUAL_VALUATION_{residual_valuation_status.upper()}: "
                "Cannot confirm profitability without complete depth-aware residual valuation."
            )
            rejection_reasons.extend(valuation_reasons)
        else:
            net_profit = total_portfolio_value - initial_investment
            net_return_percent = (net_profit / initial_investment) * Decimal("100")

            is_mathematically_profitable = (
                net_profit > Decimal("0") and net_return_percent >= self._min_profit_percent
            )
            if not is_mathematically_profitable:
                rejection_reasons.append(
                    f"BELOW_MIN_PROFIT: Net return {net_return_percent:.4f}% is below "
                    f"minimum threshold {self._min_profit_percent:.4f}%."
                )

            if not is_mathematically_profitable or overall_constraints_status == "failed":
                execution_eligibility = "rejected"
            elif overall_constraints_status == "passed":
                execution_eligibility = "eligible"
            else:
                execution_eligibility = "unverified"
                rejection_reasons.append(
                    "CONSTRAINTS_UNAVAILABLE: Mathematical profit detected, but required "
                    "exchange market constraints are missing or incomplete."
                )

        opportunity = TriangularOpportunity(
            exchange=cycle.exchange,
            cycle=cycle.symbols,
            path=cycle.path,
            start_asset=cycle.start_asset,
            initial_investment=initial_investment,
            final_balance=final_start_asset_balance,
            total_portfolio_value=total_portfolio_value,
            residual_balances=tuple(residual_balances),
            unvalued_residuals=tuple(unvalued_residuals),
            residual_valuation_status=residual_valuation_status,
            gross_profit=gross_profit,
            total_fees=total_fees,
            net_profit=net_profit,
            net_return_percent=net_return_percent,
            legs=tuple(leg_results),
            market_data_timestamps=timestamps,
            detection_timestamp=detection_ts,
            is_mathematically_profitable=is_mathematically_profitable,
            is_profitable=is_mathematically_profitable,
            constraints_status=overall_constraints_status,
            execution_eligibility=execution_eligibility,
            rejection_reasons=tuple(rejection_reasons),
        )

        self._logger.info(
            "Evaluated triangular cycle",
            extra={
                "event": "triangular_cycle_evaluated",
                "exchange": opportunity.exchange,
                "path": opportunity.path,
                "is_mathematically_profitable": opportunity.is_mathematically_profitable,
                "constraints_status": opportunity.constraints_status,
                "execution_eligibility": opportunity.execution_eligibility,
                "residual_valuation_status": opportunity.residual_valuation_status,
                "net_return_percent": str(opportunity.net_return_percent),
                "residual_count": len(opportunity.residual_balances),
                "unvalued_residual_count": len(opportunity.unvalued_residuals),
            },
        )
        return opportunity

    def scan_exchange(
        self,
        exchange: str,
        order_books: Sequence[OrderBookSnapshot],
        *,
        start_asset: str = "USDT",
        initial_investment: Decimal,
        constraints_by_symbol: Mapping[str, MarketConstraints] | None = None,
        now: datetime | None = None,
    ) -> list[TriangularOpportunity]:
        """Discover and evaluate all triangular cycles on a single exchange."""
        exchange_id = exchange.strip().lower()
        books_by_symbol: dict[str, OrderBookSnapshot] = {
            book.symbol.upper(): book
            for book in order_books
            if book.exchange.lower() == exchange_id
        }
        cycles = find_triangular_cycles(
            exchange_id,
            tuple(books_by_symbol.keys()),
            start_asset=start_asset,
        )
        opportunities = [
            self.evaluate_cycle(
                cycle,
                books_by_symbol,
                initial_investment,
                constraints_by_symbol=constraints_by_symbol,
                now=now,
            )
            for cycle in cycles
        ]
        opportunities.sort(
            key=lambda opp: (
                opp.execution_eligibility == "eligible",
                opp.is_mathematically_profitable,
                opp.net_return_percent if opp.net_return_percent is not None else Decimal("-999999"),
            ),
            reverse=True,
        )
        return opportunities

    def scan_snapshot(
        self,
        snapshot: CollectionSnapshot,
        *,
        start_asset: str = "USDT",
        initial_investment: Decimal,
        constraints_by_exchange: Mapping[str, Mapping[str, MarketConstraints]] | None = None,
        now: datetime | None = None,
    ) -> list[TriangularOpportunity]:
        """Evaluate triangular cycles independently per exchange in a CollectionSnapshot."""
        all_opportunities: list[TriangularOpportunity] = []
        for exchange in snapshot.exchanges:
            ex_constraints = (
                constraints_by_exchange.get(exchange.lower())
                if constraints_by_exchange
                else None
            )
            all_opportunities.extend(
                self.scan_exchange(
                    exchange,
                    snapshot.order_books,
                    start_asset=start_asset,
                    initial_investment=initial_investment,
                    constraints_by_symbol=ex_constraints,
                    now=now,
                )
            )
        all_opportunities.sort(
            key=lambda opp: (
                opp.execution_eligibility == "eligible",
                opp.is_mathematically_profitable,
                opp.net_return_percent if opp.net_return_percent is not None else Decimal("-999999"),
            ),
            reverse=True,
        )
        return all_opportunities
