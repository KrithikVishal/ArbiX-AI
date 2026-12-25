"""Depth-aware triangular arbitrage detection engine for ArbiX AI.

Business logic is strictly deterministic, Decimal-based, and independent of CCXT.
Never uses last-traded prices to detect profitability; every conversion leg walks
real order-book levels on the correct side of the book:
- ``BASE -> QUOTE`` (``sell_base``): executes against **bids** (descending price).
- ``QUOTE -> BASE`` (``buy_base``): executes against **asks** (ascending price).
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
    MarketConstraints,
    TriangularOpportunity,
)


class ConversionError(ValueError):
    """Raised when a single order-book conversion cannot be executed safely."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _round_down_precision(value: Decimal, decimals: int) -> Decimal:
    quant = Decimal("1") if decimals == 0 else Decimal("1").scaleb(-decimals)
    return value.quantize(quant, rounding=ROUND_DOWN)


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


def convert_using_order_book(
    order_book: OrderBookSnapshot,
    *,
    input_asset: str,
    input_amount: Decimal,
    fee_rate: Decimal,
    constraints: MarketConstraints | None = None,
) -> ConversionLegResult:
    """Convert ``input_amount`` of ``input_asset`` using full order-book depth.

    Determines direction automatically from ``order_book.symbol`` (``BASE/QUOTE``):
    - ``input_asset == BASE`` -> ``sell_base`` against **bids**
    - ``input_asset == QUOTE`` -> ``buy_base`` against **asks**

    Applies ``constraints`` when provided (never inventing missing metadata),
    and deducts ``fee_rate`` from the output asset.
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
    base_asset, quote_asset = order_book.symbol.upper().split("/", 1)
    asset = input_asset.strip().upper()

    if asset == base_asset:
        direction: ConversionDirection = "sell_base"
        output_asset = quote_asset
        effective_input = input_amount
        if constraints is not None and constraints.amount_precision is not None:
            effective_input = _round_down_precision(input_amount, constraints.amount_precision)
            if effective_input <= Decimal("0"):
                raise ConversionError(
                    "PRECISION_ROUNDED_ZERO",
                    f"Input amount {input_amount} {base_asset} rounds down to 0 "
                    f"at precision {constraints.amount_precision}.",
                )
        gross_output, base_consumed, levels_consumed = _walk_bids_sell_base(
            order_book.bids, effective_input
        )
        quote_consumed = gross_output
        effective_price = gross_output / base_consumed
    elif asset == quote_asset:
        direction = "buy_base"
        output_asset = base_asset
        effective_input = input_amount
        gross_output, quote_consumed, levels_consumed = _walk_asks_buy_base(
            order_book.asks, effective_input
        )
        if constraints is not None and constraints.amount_precision is not None:
            rounded_base = _round_down_precision(gross_output, constraints.amount_precision)
            if rounded_base <= Decimal("0"):
                raise ConversionError(
                    "PRECISION_ROUNDED_ZERO",
                    f"Output amount {gross_output} {base_asset} rounds down to 0 "
                    f"at precision {constraints.amount_precision}.",
                )
            gross_output = rounded_base
        base_consumed = gross_output
        effective_price = quote_consumed / base_consumed
    else:
        raise ConversionError(
            "ASSET_MISMATCH",
            f"Asset '{asset}' does not match trading pair '{order_book.symbol}'.",
        )

    # Enforce exchange market constraints only when metadata is explicitly supplied.
    constraints_status: ConstraintCheckStatus = "unavailable"
    if constraints is not None and constraints.has_any_constraint:
        constraints_status = "passed"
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

    return ConversionLegResult(
        symbol=order_book.symbol,
        direction=direction,
        input_asset=asset,
        output_asset=output_asset,
        input_amount=effective_input,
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
                is_profitable=False,
                constraints_status="unavailable",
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
                is_profitable=False,
                constraints_status="unavailable",
                rejection_reasons=(f"MISSING_FEE_CONFIG: {exc}",),
            )

        # Normalize symbol lookup map.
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
                is_profitable=False,
                constraints_status="unavailable",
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
                is_profitable=False,
                constraints_status="unavailable",
                rejection_reasons=(
                    f"TIMESTAMP_INCONSISTENCY: Order book timestamp spread {skew_seconds:.2f}s "
                    f"exceeds max allowed {self._max_timestamp_skew_seconds:.2f}s.",
                ),
            )

        # 3. Execute the 3 fee-adjusted conversion legs.
        current_amount = initial_investment
        leg_results: list[ConversionLegResult] = []
        leg_statuses: list[ConstraintCheckStatus] = []

        for leg, book in zip(cycle.legs, cycle_books):
            constraints = normalized_constraints.get(leg.symbol)
            try:
                result = convert_using_order_book(
                    book,
                    input_asset=leg.input_asset,
                    input_amount=current_amount,
                    fee_rate=taker_fee,
                    constraints=constraints,
                )
            except ConversionError as exc:
                status: ConstraintCheckStatus = (
                    "failed"
                    if exc.code in ("MIN_AMOUNT_VIOLATION", "MIN_COST_VIOLATION", "PRECISION_ROUNDED_ZERO")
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
                    is_profitable=False,
                    constraints_status=status,
                    rejection_reasons=(f"{exc.code} ({leg.symbol}): {exc.message}",),
                )

            leg_results.append(result)
            leg_statuses.append(result.constraints_status)
            current_amount = result.net_output_amount

        final_balance = current_amount

        # 4. Run zero-fee reference simulation to measure gross profit and fee drag in start_asset.
        gross_profit: Decimal | None = None
        total_fees: Decimal | None = None
        try:
            gross_current = initial_investment
            for leg, book in zip(cycle.legs, cycle_books):
                constraints = normalized_constraints.get(leg.symbol)
                gross_leg = convert_using_order_book(
                    book,
                    input_asset=leg.input_asset,
                    input_amount=gross_current,
                    fee_rate=Decimal("0"),
                    constraints=constraints,
                )
                gross_current = gross_leg.net_output_amount
            gross_final_balance = gross_current
            gross_profit = gross_final_balance - initial_investment
            total_fees = gross_final_balance - final_balance
        except ConversionError:
            # Zero-fee amounts are slightly larger than fee-adjusted amounts; if the book
            # fits the fee-adjusted path right at the edge, do not crash the scan.
            gross_profit = None
            total_fees = None

        net_profit = final_balance - initial_investment
        net_return_percent = (net_profit / initial_investment) * Decimal("100")

        if all(s == "passed" for s in leg_statuses):
            overall_constraints_status: ConstraintCheckStatus = "passed"
        elif any(s == "failed" for s in leg_statuses):
            overall_constraints_status = "failed"
        else:
            overall_constraints_status = "unavailable"

        is_profitable = net_profit > Decimal("0") and net_return_percent >= self._min_profit_percent
        if not is_profitable:
            rejection_reasons.append(
                f"BELOW_MIN_PROFIT: Net return {net_return_percent:.4f}% is below "
                f"minimum threshold {self._min_profit_percent:.4f}%."
            )

        opportunity = TriangularOpportunity(
            exchange=cycle.exchange,
            cycle=cycle.symbols,
            path=cycle.path,
            start_asset=cycle.start_asset,
            initial_investment=initial_investment,
            final_balance=final_balance,
            gross_profit=gross_profit,
            total_fees=total_fees,
            net_profit=net_profit,
            net_return_percent=net_return_percent,
            legs=tuple(leg_results),
            market_data_timestamps=timestamps,
            detection_timestamp=detection_ts,
            is_profitable=is_profitable,
            constraints_status=overall_constraints_status,
            rejection_reasons=tuple(rejection_reasons),
        )

        self._logger.info(
            "Evaluated triangular cycle",
            extra={
                "event": "triangular_cycle_evaluated",
                "exchange": opportunity.exchange,
                "path": opportunity.path,
                "is_profitable": opportunity.is_profitable,
                "net_return_percent": str(opportunity.net_return_percent),
                "constraints_status": opportunity.constraints_status,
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
                opp.is_profitable,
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
                opp.is_profitable,
                opp.net_return_percent if opp.net_return_percent is not None else Decimal("-999999"),
            ),
            reverse=True,
        )
        return all_opportunities
