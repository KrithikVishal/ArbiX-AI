"""Depth-aware cross-exchange spot arbitrage detection engine for ArbiX AI.

Read-only detection and simulation only (no order placement, transfers, or
balance mutations). Reuses the existing ``FeeSchedule``, ``apply_output_fee``,
``MarketDataValidator``, ``OrderBookSnapshot``, and triangular liquidity ledger
utilities without modifying triangular arbitrage behavior.

Inventory & transfer assumptions:
- Assumes **pre-funded inventory** on both exchanges:
  - ``quote_currency`` must already sit on ``buy_exchange``.
  - ``base_currency`` must already sit on ``sell_exchange``.
- Does NOT assume instantaneous or automatic inter-exchange transfers.
- If available balances are not provided, ``capital_availability_status`` is
  marked ``"unverified"`` and ``execution_eligibility`` is never ``"eligible"``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from itertools import combinations
from typing import Mapping, Sequence

from app.data.collector import CollectionSnapshot
from app.data.models import OrderBookSnapshot
from app.data.validator import MarketDataValidator
from app.risk.fees import FeeSchedule, apply_output_fee
from app.strategies.opportunity import (
    CapitalAvailabilityStatus,
    ConstraintCheckStatus,
    CrossExchangeOpportunity,
    DataFreshnessStatus,
    ExecutionEligibility,
    MarketConstraints,
)
from app.strategies.triangular import (
    ConversionError,
    _LiquidityLedger,
    _consume_asks_buy_base,
    _consume_asks_for_exact_base,
    _consume_bids_sell_base,
    _round_down_amount,
)


def _split_spot_symbol(symbol: str) -> tuple[str, str] | None:
    """Parse a spot ``BASE/QUOTE`` symbol, rejecting derivatives and malformed names."""
    cleaned = symbol.strip().upper()
    if not cleaned or ":" in cleaned or "/" not in cleaned:
        return None
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1] or parts[0] == parts[1]:
        return None
    return parts[0], parts[1]


def _classify_freshness(issue_codes: set[str]) -> DataFreshnessStatus:
    if "STALE_DATA" in issue_codes:
        return "stale"
    if "FUTURE_TIMESTAMP" in issue_codes:
        return "future"
    return "invalid"


def _safe_non_negative_decimal(value: object) -> Decimal | None:
    """Safely convert a balance value to a finite non-negative Decimal."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not dec.is_finite() or dec < Decimal("0"):
        return None
    return dec


def _evaluate_capital_availability(
    *,
    buy_exchange: str,
    sell_exchange: str,
    quote_currency: str,
    base_currency: str,
    required_quote: Decimal,
    required_base: Decimal,
    available_balances: object,
) -> tuple[CapitalAvailabilityStatus, str | None]:
    """Verify pre-funded inventory on both exchanges with strict validation.

    Never crashes on malformed user-provided balance mappings:
    - Missing balances / missing keys -> ``"unverified"``
    - Malformed, negative, NaN, or Infinity values -> ``"unverified"`` with
      an explicit ``INVALID_CAPITAL_BALANCE`` reason (never eligible).
    - Valid balances below required -> ``"insufficient"``
    - Valid balances >= required -> ``"available"``
    """
    if available_balances is None:
        return (
            "unverified",
            "CAPITAL_UNVERIFIED: Pre-funded balances on buy/sell exchanges were not provided.",
        )

    if not isinstance(available_balances, Mapping):
        return (
            "unverified",
            "INVALID_CAPITAL_BALANCE: available_balances must be a mapping of exchange IDs to asset balances.",
        )

    normalized_exchanges: dict[str, object] = {}
    for ex_key, ex_val in available_balances.items():
        if not isinstance(ex_key, str) or not ex_key.strip():
            return (
                "unverified",
                f"INVALID_CAPITAL_BALANCE: Invalid exchange identifier {ex_key!r}.",
            )
        norm_ex = ex_key.strip().lower()
        if norm_ex in normalized_exchanges:
            return (
                "unverified",
                f"INVALID_CAPITAL_BALANCE: Duplicate normalized exchange identifier '{norm_ex}'.",
            )
        normalized_exchanges[norm_ex] = ex_val

    buy_raw = normalized_exchanges.get(buy_exchange)
    sell_raw = normalized_exchanges.get(sell_exchange)

    if buy_raw is None or sell_raw is None:
        return (
            "unverified",
            f"CAPITAL_UNVERIFIED: Missing pre-funded balance mapping for "
            f"'{buy_exchange}' or '{sell_exchange}'.",
        )

    if not isinstance(buy_raw, Mapping) or not isinstance(sell_raw, Mapping):
        return (
            "unverified",
            f"INVALID_CAPITAL_BALANCE: Balance entries for '{buy_exchange}' and "
            f"'{sell_exchange}' must be mappings of asset symbols to numeric amounts.",
        )

    buy_map: dict[str, object] = {}
    for asset_key, asset_val in buy_raw.items():
        if not isinstance(asset_key, str) or not asset_key.strip():
            return (
                "unverified",
                f"INVALID_CAPITAL_BALANCE: Invalid asset identifier {asset_key!r} on '{buy_exchange}'.",
            )
        norm_asset = asset_key.strip().upper()
        if norm_asset in buy_map:
            return (
                "unverified",
                f"INVALID_CAPITAL_BALANCE: Duplicate normalized asset identifier '{norm_asset}' on '{buy_exchange}'.",
            )
        buy_map[norm_asset] = asset_val

    sell_map: dict[str, object] = {}
    for asset_key, asset_val in sell_raw.items():
        if not isinstance(asset_key, str) or not asset_key.strip():
            return (
                "unverified",
                f"INVALID_CAPITAL_BALANCE: Invalid asset identifier {asset_key!r} on '{sell_exchange}'.",
            )
        norm_asset = asset_key.strip().upper()
        if norm_asset in sell_map:
            return (
                "unverified",
                f"INVALID_CAPITAL_BALANCE: Duplicate normalized asset identifier '{norm_asset}' on '{sell_exchange}'.",
            )
        sell_map[norm_asset] = asset_val

    if quote_currency not in buy_map or base_currency not in sell_map:
        return (
            "unverified",
            f"CAPITAL_UNVERIFIED: Missing pre-funded balance entry for "
            f"{quote_currency} on '{buy_exchange}' or {base_currency} on '{sell_exchange}'.",
        )

    available_quote = _safe_non_negative_decimal(buy_map[quote_currency])
    if available_quote is None:
        return (
            "unverified",
            f"INVALID_CAPITAL_BALANCE: Invalid balance value {buy_map[quote_currency]!r} "
            f"for {quote_currency} on '{buy_exchange}'.",
        )

    available_base = _safe_non_negative_decimal(sell_map[base_currency])
    if available_base is None:
        return (
            "unverified",
            f"INVALID_CAPITAL_BALANCE: Invalid balance value {sell_map[base_currency]!r} "
            f"for {base_currency} on '{sell_exchange}'.",
        )

    if available_quote < required_quote or available_base < required_base:
        return (
            "insufficient",
            f"INSUFFICIENT_CAPITAL: Requires {required_quote} {quote_currency} on '{buy_exchange}' "
            f"(available: {available_quote}) and {required_base} {base_currency} on "
            f"'{sell_exchange}' (available: {available_base}).",
        )

    return "available", None


def _simulate_pair_execution(
    *,
    symbol: str,
    buy_book: OrderBookSnapshot,
    sell_book: OrderBookSnapshot,
    requested_quote: Decimal,
    buy_fee_rate: Decimal,
    sell_fee_rate: Decimal,
    buy_constraints: MarketConstraints | None,
    sell_constraints: MarketConstraints | None,
) -> dict[str, object]:
    """Run an isolated two-leg buy(asks)->sell(bids) simulation with fresh ledgers."""
    buy_ledger = _LiquidityLedger({symbol: buy_book})
    sell_ledger = _LiquidityLedger({symbol: sell_book})

    # --- Buy leg: spend quote against asks on buy_exchange ---
    ask_levels = buy_ledger.get_asks(symbol, buy_book)
    raw_base, raw_quote_spent, buy_levels, updated_asks = _consume_asks_buy_base(
        ask_levels, requested_quote
    )
    gross_base = raw_base
    quote_spent = raw_quote_spent

    if buy_constraints is not None and buy_constraints.amount_precision is not None:
        rounded_base = _round_down_amount(
            raw_base,
            buy_constraints.amount_precision,  # type: ignore[arg-type]
            buy_constraints.amount_precision_mode,
        )
        if rounded_base <= Decimal("0"):
            raise ConversionError(
                "PRECISION_ROUNDED_ZERO",
                f"Buy output {raw_base} rounds down to 0 on {buy_book.exchange}.",
            )
        exact_quote_cost, buy_levels, updated_asks = _consume_asks_for_exact_base(
            ask_levels, rounded_base
        )
        gross_base = rounded_base
        quote_spent = exact_quote_cost

    residual_quote = requested_quote - quote_spent
    if residual_quote < Decimal("0"):
        raise ConversionError(
            "INSUFFICIENT_LIQUIDITY",
            f"Rounded buy cost {quote_spent} exceeds requested quote {requested_quote}.",
        )

    if buy_constraints is not None:
        if buy_constraints.min_amount is not None and gross_base < buy_constraints.min_amount:
            raise ConversionError(
                "MIN_AMOUNT_VIOLATION",
                f"Buy base quantity {gross_base} below min_amount {buy_constraints.min_amount} on {buy_book.exchange}.",
            )
        if buy_constraints.min_cost is not None and quote_spent < buy_constraints.min_cost:
            raise ConversionError(
                "MIN_COST_VIOLATION",
                f"Buy notional {quote_spent} below min_cost {buy_constraints.min_cost} on {buy_book.exchange}.",
            )

    net_base, buy_fee = apply_output_fee(gross_base, buy_fee_rate)
    buy_ledger.set_asks(symbol, updated_asks)

    # --- Sell leg: sell net_base against bids on sell_exchange ---
    sell_base_executed = net_base
    if sell_constraints is not None and sell_constraints.amount_precision is not None:
        sell_base_executed = _round_down_amount(
            net_base,
            sell_constraints.amount_precision,  # type: ignore[arg-type]
            sell_constraints.amount_precision_mode,
        )
        if sell_base_executed <= Decimal("0"):
            raise ConversionError(
                "PRECISION_ROUNDED_ZERO",
                f"Sell input {net_base} rounds down to 0 on {sell_book.exchange}.",
            )

    residual_base = net_base - sell_base_executed
    bid_levels = sell_ledger.get_bids(symbol, sell_book)
    gross_quote_proceeds, base_sold, sell_levels, updated_bids = _consume_bids_sell_base(
        bid_levels, sell_base_executed
    )

    if sell_constraints is not None:
        if sell_constraints.min_amount is not None and base_sold < sell_constraints.min_amount:
            raise ConversionError(
                "MIN_AMOUNT_VIOLATION",
                f"Sell base quantity {base_sold} below min_amount {sell_constraints.min_amount} on {sell_book.exchange}.",
            )
        if sell_constraints.min_cost is not None and gross_quote_proceeds < sell_constraints.min_cost:
            raise ConversionError(
                "MIN_COST_VIOLATION",
                f"Sell notional {gross_quote_proceeds} below min_cost {sell_constraints.min_cost} on {sell_book.exchange}.",
            )

    net_quote_proceeds, sell_fee = apply_output_fee(gross_quote_proceeds, sell_fee_rate)
    sell_ledger.set_bids(symbol, updated_bids)

    buy_avg_price = quote_spent / gross_base
    sell_avg_price = gross_quote_proceeds / base_sold
    net_profit = net_quote_proceeds - quote_spent
    net_return_percent = (net_profit / quote_spent) * Decimal("100")

    return {
        "buy_avg_price": buy_avg_price,
        "sell_avg_price": sell_avg_price,
        "gross_base_quantity": gross_base,
        "net_base_quantity": net_base,
        "sell_base_quantity": base_sold,
        "quote_amount_spent": quote_spent,
        "gross_quote_proceeds": gross_quote_proceeds,
        "net_quote_proceeds": net_quote_proceeds,
        "buy_fee": buy_fee,
        "sell_fee": sell_fee,
        "residual_quote": residual_quote,
        "residual_base": residual_base,
        "net_profit": net_profit,
        "net_return_percent": net_return_percent,
        "buy_levels_consumed": buy_levels,
        "sell_levels_consumed": sell_levels,
    }


class CrossExchangeArbitrageEngine:
    """Evaluates two-exchange spot arbitrage directions on validated order books."""

    def __init__(
        self,
        fee_schedule: FeeSchedule,
        *,
        validator: MarketDataValidator | None = None,
        min_profit_percent: Decimal = Decimal("0.30"),
        min_net_profit: Decimal = Decimal("0"),
        max_timestamp_skew_seconds: float = 5.0,
        logger: logging.Logger | None = None,
    ) -> None:
        if not min_profit_percent.is_finite() or min_profit_percent < Decimal("0"):
            raise ValueError("min_profit_percent must be a finite non-negative Decimal.")
        if not min_net_profit.is_finite() or min_net_profit < Decimal("0"):
            raise ValueError("min_net_profit must be a finite non-negative Decimal.")
        if max_timestamp_skew_seconds < 0:
            raise ValueError("max_timestamp_skew_seconds cannot be negative.")

        self._fee_schedule = fee_schedule
        self._validator = validator or MarketDataValidator()
        self._min_profit_percent = min_profit_percent
        self._min_net_profit = min_net_profit
        self._max_timestamp_skew_seconds = max_timestamp_skew_seconds
        self._logger = logger or logging.getLogger("arbix_ai.cross_exchange")

    def evaluate_direction(
        self,
        *,
        symbol: str,
        buy_exchange: str,
        sell_exchange: str,
        buy_book: OrderBookSnapshot | None,
        sell_book: OrderBookSnapshot | None,
        quote_amount: Decimal,
        buy_constraints: MarketConstraints | None = None,
        sell_constraints: MarketConstraints | None = None,
        available_balances: Mapping[str, Mapping[str, Decimal]] | None = None,
        now: datetime | None = None,
    ) -> CrossExchangeOpportunity:
        """Evaluate one directed opportunity: buy ``symbol`` on ``buy_exchange``, sell on ``sell_exchange``."""
        detection_ts = now.astimezone(timezone.utc) if now else datetime.now(timezone.utc)
        norm_symbol = symbol.strip().upper()
        buy_ex = buy_exchange.strip().lower()
        sell_ex = sell_exchange.strip().lower()
        parsed = _split_spot_symbol(norm_symbol)
        base_ccy, quote_ccy = parsed if parsed is not None else ("", "")

        if not isinstance(quote_amount, Decimal):
            quote_amount = Decimal(str(quote_amount))

        def _reject(
            reason: str,
            *,
            freshness: DataFreshnessStatus = "invalid",
            constraints_status: ConstraintCheckStatus = "unavailable",
            timestamps: tuple[datetime, ...] = (),
        ) -> CrossExchangeOpportunity:
            return CrossExchangeOpportunity(
                symbol=norm_symbol,
                base_currency=base_ccy,
                quote_currency=quote_ccy,
                buy_exchange=buy_ex,
                sell_exchange=sell_ex,
                requested_quote_amount=quote_amount,
                order_book_timestamps=timestamps,
                detection_timestamp=detection_ts,
                data_freshness_status=freshness,
                constraints_status=constraints_status,
                capital_availability_status="unverified",
                is_mathematically_profitable=False,
                execution_eligibility="rejected",
                rejection_reasons=(reason,),
            )

        if parsed is None:
            return _reject(
                f"INVALID_OR_DERIVATIVE_SYMBOL: '{symbol}' is not a valid spot BASE/QUOTE pair."
            )
        if buy_ex == sell_ex:
            return _reject(
                f"SAME_EXCHANGE: Cross-exchange arbitrage requires distinct exchanges (got '{buy_ex}')."
            )
        if not quote_amount.is_finite() or quote_amount <= Decimal("0"):
            return _reject("INVALID_AMOUNT: quote_amount must be a finite positive Decimal.")

        if buy_book is None:
            return _reject(f"MISSING_ORDER_BOOK: Missing order book for {norm_symbol} on '{buy_ex}'.")
        if sell_book is None:
            return _reject(f"MISSING_ORDER_BOOK: Missing order book for {norm_symbol} on '{sell_ex}'.")

        timestamps = (buy_book.timestamp, sell_book.timestamp)

        # Validate exact internal symbol identity.
        if buy_book.symbol.strip().upper() != norm_symbol:
            return _reject(
                f"SYMBOL_MISMATCH: Buy book symbol is '{buy_book.symbol}', expected '{norm_symbol}'.",
                timestamps=timestamps,
            )
        if sell_book.symbol.strip().upper() != norm_symbol:
            return _reject(
                f"SYMBOL_MISMATCH: Sell book symbol is '{sell_book.symbol}', expected '{norm_symbol}'.",
                timestamps=timestamps,
            )

        # Validate exact exchange identity.
        if buy_book.exchange.strip().lower() != buy_ex:
            return _reject(
                f"EXCHANGE_MISMATCH: Buy book belongs to '{buy_book.exchange}', expected '{buy_ex}'.",
                timestamps=timestamps,
            )
        if sell_book.exchange.strip().lower() != sell_ex:
            return _reject(
                f"EXCHANGE_MISMATCH: Sell book belongs to '{sell_book.exchange}', expected '{sell_ex}'.",
                timestamps=timestamps,
            )

        # Validate freshness, emptiness, ordering, crossed levels.
        issue_codes: set[str] = set()
        val_messages: list[str] = []
        for label, book in (("buy", buy_book), ("sell", sell_book)):
            res = self._validator.validate_order_book(book, now=now)
            if not res.is_valid:
                issue_codes.update(issue.code for issue in res.issues)
                val_messages.append(f"{label} ({book.exchange}): {'; '.join(res.error_messages)}")
        if val_messages:
            return _reject(
                f"INVALID_ORDER_BOOK: {' | '.join(val_messages)}",
                freshness=_classify_freshness(issue_codes),
                timestamps=timestamps,
            )

        # Enforce timestamp skew between the two exchanges.
        skew_seconds = abs((buy_book.timestamp - sell_book.timestamp).total_seconds())
        if skew_seconds > self._max_timestamp_skew_seconds:
            return _reject(
                f"TIMESTAMP_INCONSISTENCY: Spread {skew_seconds:.2f}s exceeds max allowed "
                f"{self._max_timestamp_skew_seconds:.2f}s.",
                freshness="skewed",
                timestamps=timestamps,
            )

        # Resolve independent per-exchange taker fees.
        try:
            buy_fee_rate = self._fee_schedule.get_taker_fee(buy_ex)
            sell_fee_rate = self._fee_schedule.get_taker_fee(sell_ex)
        except KeyError as exc:
            return _reject(
                f"MISSING_FEE_CONFIG: {exc}",
                freshness="fresh",
                timestamps=timestamps,
            )

        # Execute fee-inclusive simulation on its own fresh liquidity ledgers.
        try:
            sim = _simulate_pair_execution(
                symbol=norm_symbol,
                buy_book=buy_book,
                sell_book=sell_book,
                requested_quote=quote_amount,
                buy_fee_rate=buy_fee_rate,
                sell_fee_rate=sell_fee_rate,
                buy_constraints=buy_constraints,
                sell_constraints=sell_constraints,
            )
        except ConversionError as exc:
            c_status: ConstraintCheckStatus = (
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
            return _reject(
                f"{exc.code}: {exc.message}",
                freshness="fresh",
                constraints_status=c_status,
                timestamps=timestamps,
            )

        # Actual fee accounting (separate from zero-fee execution/quantity delta).
        buy_fee_val: Decimal = sim["buy_fee"]  # type: ignore[assignment]
        buy_avg_price_val: Decimal = sim["buy_avg_price"]  # type: ignore[assignment]
        sell_fee_val: Decimal = sim["sell_fee"]  # type: ignore[assignment]
        buy_fee_quote_equivalent = buy_fee_val * buy_avg_price_val
        total_fees_quote = buy_fee_quote_equivalent + sell_fee_val

        # Execute independent zero-fee reference simulation on separate fresh ledgers.
        gross_profit: Decimal | None = None
        gross_to_net_execution_delta_quote: Decimal | None = None
        try:
            gross_sim = _simulate_pair_execution(
                symbol=norm_symbol,
                buy_book=buy_book,
                sell_book=sell_book,
                requested_quote=quote_amount,
                buy_fee_rate=Decimal("0"),
                sell_fee_rate=Decimal("0"),
                buy_constraints=buy_constraints,
                sell_constraints=sell_constraints,
            )
            gross_profit = gross_sim["net_profit"]  # type: ignore[assignment]
            gross_to_net_execution_delta_quote = gross_profit - sim["net_profit"]  # type: ignore[operator]
        except ConversionError:
            gross_profit = None
            gross_to_net_execution_delta_quote = None

        # Constraint completeness: both exchanges must supply complete metadata to pass.
        if (
            buy_constraints is not None
            and sell_constraints is not None
            and buy_constraints.has_complete_constraints
            and sell_constraints.has_complete_constraints
        ):
            constraints_status: ConstraintCheckStatus = "passed"
        else:
            constraints_status = "unavailable"

        quote_spent: Decimal = sim["quote_amount_spent"]  # type: ignore[assignment]
        sell_base_qty: Decimal = sim["sell_base_quantity"]  # type: ignore[assignment]
        net_profit: Decimal = sim["net_profit"]  # type: ignore[assignment]
        net_return_percent: Decimal = sim["net_return_percent"]  # type: ignore[assignment]

        rejection_reasons: list[str] = []

        # Evaluate mathematical profitability.
        is_mathematically_profitable = (
            net_profit > Decimal("0")
            and net_profit >= self._min_net_profit
            and net_return_percent >= self._min_profit_percent
        )
        if not is_mathematically_profitable:
            rejection_reasons.append(
                f"BELOW_MIN_PROFIT: net={net_profit:.6f} {quote_ccy} ({net_return_percent:.4f}%) "
                f"below threshold (min_profit={self._min_net_profit}, "
                f"min_return={self._min_profit_percent}%)."
            )

        # Evaluate pre-funded capital availability.
        capital_status, capital_reason = _evaluate_capital_availability(
            buy_exchange=buy_ex,
            sell_exchange=sell_ex,
            quote_currency=quote_ccy,
            base_currency=base_ccy,
            required_quote=quote_spent,
            required_base=sell_base_qty,
            available_balances=available_balances,
        )
        if capital_reason is not None:
            rejection_reasons.append(capital_reason)

        if constraints_status == "unavailable" and is_mathematically_profitable:
            rejection_reasons.append(
                "CONSTRAINTS_UNAVAILABLE: Complete exchange constraints are missing for buy/sell leg."
            )

        # Execution eligibility requires ALL four conditions.
        if (
            not is_mathematically_profitable
            or constraints_status == "failed"
            or capital_status == "insufficient"
        ):
            execution_eligibility: ExecutionEligibility = "rejected"
        elif constraints_status == "passed" and capital_status == "available":
            execution_eligibility = "eligible"
        else:
            execution_eligibility = "unverified"

        opp = CrossExchangeOpportunity(
            symbol=norm_symbol,
            base_currency=base_ccy,
            quote_currency=quote_ccy,
            buy_exchange=buy_ex,
            sell_exchange=sell_ex,
            requested_quote_amount=quote_amount,
            buy_avg_price=buy_avg_price_val,
            sell_avg_price=sim["sell_avg_price"],  # type: ignore[arg-type]
            gross_base_quantity=sim["gross_base_quantity"],  # type: ignore[arg-type]
            net_base_quantity=sim["net_base_quantity"],  # type: ignore[arg-type]
            sell_base_quantity=sell_base_qty,
            quote_amount_spent=quote_spent,
            gross_quote_proceeds=sim["gross_quote_proceeds"],  # type: ignore[arg-type]
            net_quote_proceeds=sim["net_quote_proceeds"],  # type: ignore[arg-type]
            buy_fee=buy_fee_val,
            buy_fee_asset=base_ccy,
            sell_fee=sell_fee_val,
            sell_fee_asset=quote_ccy,
            buy_fee_rate=buy_fee_rate,
            sell_fee_rate=sell_fee_rate,
            buy_fee_quote_equivalent=buy_fee_quote_equivalent,
            total_fees_quote=total_fees_quote,
            gross_to_net_execution_delta_quote=gross_to_net_execution_delta_quote,
            residual_quote_on_buy_exchange=sim["residual_quote"],  # type: ignore[arg-type]
            residual_base_on_buy_exchange=sim["residual_base"],  # type: ignore[arg-type]
            gross_profit=gross_profit,
            net_profit=net_profit,
            net_return_percent=net_return_percent,
            required_quote_balance=quote_spent,
            required_base_balance=sell_base_qty,
            buy_levels_consumed=sim["buy_levels_consumed"],  # type: ignore[arg-type]
            sell_levels_consumed=sim["sell_levels_consumed"],  # type: ignore[arg-type]
            order_book_timestamps=timestamps,
            detection_timestamp=detection_ts,
            data_freshness_status="fresh",
            constraints_status=constraints_status,
            capital_availability_status=capital_status,
            is_mathematically_profitable=is_mathematically_profitable,
            execution_eligibility=execution_eligibility,
            rejection_reasons=tuple(rejection_reasons),
        )

        self._logger.info(
            "Evaluated cross-exchange opportunity",
            extra={
                "event": "cross_exchange_evaluated",
                "symbol": opp.symbol,
                "buy_exchange": opp.buy_exchange,
                "sell_exchange": opp.sell_exchange,
                "is_mathematically_profitable": opp.is_mathematically_profitable,
                "constraints_status": opp.constraints_status,
                "capital_availability_status": opp.capital_availability_status,
                "execution_eligibility": opp.execution_eligibility,
                "net_return_percent": str(opp.net_return_percent),
                "net_profit": str(opp.net_profit),
            },
        )
        return opp

    def scan_snapshot(
        self,
        snapshot: CollectionSnapshot,
        *,
        quote_amount: Decimal,
        constraints_by_exchange: Mapping[str, Mapping[str, MarketConstraints]] | None = None,
        available_balances: object = None,
        now: datetime | None = None,
    ) -> list[CrossExchangeOpportunity]:
        """Discover positively verified common spot symbols across exchange pairs.

        - Rejects duplicate normalized ``(exchange, symbol)`` order books explicitly
          without silently overwriting one book with another.
        - Rejects markets lacking positive spot-market verification metadata in
          ``snapshot.verified_spot_markets``.
        """
        detection_ts = now.astimezone(timezone.utc) if now else datetime.now(timezone.utc)
        norm_quote_amount = quote_amount if isinstance(quote_amount, Decimal) else Decimal(str(quote_amount))

        # Group order books as lists so duplicate (exchange, symbol) entries are never overwritten.
        by_exchange: dict[str, dict[str, list[OrderBookSnapshot]]] = {}
        for book in snapshot.order_books:
            ex = book.exchange.strip().lower()
            sym = book.symbol.strip().upper()
            if _split_spot_symbol(sym) is None:
                continue
            by_exchange.setdefault(ex, {}).setdefault(sym, []).append(book)

        # Normalize verified spot markets map if present on snapshot.
        verified_map: dict[str, set[str]] | None = None
        if snapshot.verified_spot_markets is not None:
            verified_map = {
                ex.strip().lower(): {s.strip().upper() for s in syms if isinstance(s, str)}
                for ex, syms in snapshot.verified_spot_markets.items()
            }

        exchanges = sorted(by_exchange.keys())
        opportunities: list[CrossExchangeOpportunity] = []

        def _make_rejected(
            sym: str,
            buy_ex: str,
            sell_ex: str,
            reason: str,
        ) -> CrossExchangeOpportunity:
            parsed = _split_spot_symbol(sym)
            base_ccy, quote_ccy = parsed if parsed is not None else ("", "")
            return CrossExchangeOpportunity(
                symbol=sym,
                base_currency=base_ccy,
                quote_currency=quote_ccy,
                buy_exchange=buy_ex,
                sell_exchange=sell_ex,
                requested_quote_amount=norm_quote_amount,
                detection_timestamp=detection_ts,
                data_freshness_status="invalid",
                constraints_status="unavailable",
                capital_availability_status="unverified",
                is_mathematically_profitable=False,
                execution_eligibility="rejected",
                rejection_reasons=(reason,),
            )

        for ex_a, ex_b in combinations(exchanges, 2):
            common_symbols = sorted(set(by_exchange[ex_a].keys()) & set(by_exchange[ex_b].keys()))
            for sym in common_symbols:
                books_a = by_exchange[ex_a][sym]
                books_b = by_exchange[ex_b][sym]

                # Reject duplicate normalized (exchange, symbol) books explicitly.
                dup_reasons: list[str] = []
                if len(books_a) > 1:
                    dup_reasons.append(
                        f"DUPLICATE_ORDER_BOOK: Found {len(books_a)} books for '{sym}' on '{ex_a}'."
                    )
                if len(books_b) > 1:
                    dup_reasons.append(
                        f"DUPLICATE_ORDER_BOOK: Found {len(books_b)} books for '{sym}' on '{ex_b}'."
                    )
                if dup_reasons:
                    reason_text = "; ".join(dup_reasons)
                    opportunities.append(_make_rejected(sym, ex_a, ex_b, reason_text))
                    opportunities.append(_make_rejected(sym, ex_b, ex_a, reason_text))
                    continue

                # Require positive spot-market verification metadata for BOTH exchanges.
                if verified_map is None:
                    reason_text = (
                        f"SPOT_VERIFICATION_MISSING: Snapshot does not contain "
                        f"verified_spot_markets metadata for '{sym}'."
                    )
                    opportunities.append(_make_rejected(sym, ex_a, ex_b, reason_text))
                    opportunities.append(_make_rejected(sym, ex_b, ex_a, reason_text))
                    continue

                unverified_exchanges: list[str] = []
                if sym not in verified_map.get(ex_a, set()):
                    unverified_exchanges.append(ex_a)
                if sym not in verified_map.get(ex_b, set()):
                    unverified_exchanges.append(ex_b)
                if unverified_exchanges:
                    reason_text = (
                        f"SPOT_MARKET_UNVERIFIED: '{sym}' is not positively verified as a spot "
                        f"market on {', '.join(unverified_exchanges)}."
                    )
                    opportunities.append(_make_rejected(sym, ex_a, ex_b, reason_text))
                    opportunities.append(_make_rejected(sym, ex_b, ex_a, reason_text))
                    continue

                book_a = books_a[0]
                book_b = books_b[0]
                c_a = (
                    constraints_by_exchange.get(ex_a, {}).get(sym)
                    if constraints_by_exchange
                    else None
                )
                c_b = (
                    constraints_by_exchange.get(ex_b, {}).get(sym)
                    if constraints_by_exchange
                    else None
                )
                # Direction A: buy on A, sell on B
                opportunities.append(
                    self.evaluate_direction(
                        symbol=sym,
                        buy_exchange=ex_a,
                        sell_exchange=ex_b,
                        buy_book=book_a,
                        sell_book=book_b,
                        quote_amount=norm_quote_amount,
                        buy_constraints=c_a,
                        sell_constraints=c_b,
                        available_balances=available_balances,
                        now=now,
                    )
                )
                # Direction B: buy on B, sell on A
                opportunities.append(
                    self.evaluate_direction(
                        symbol=sym,
                        buy_exchange=ex_b,
                        sell_exchange=ex_a,
                        buy_book=book_b,
                        sell_book=book_a,
                        quote_amount=norm_quote_amount,
                        buy_constraints=c_b,
                        sell_constraints=c_a,
                        available_balances=available_balances,
                        now=now,
                    )
                )

        # Rank by eligibility, mathematical profitability, then net return percentage (NOT gross spread).
        opportunities.sort(
            key=lambda opp: (
                opp.execution_eligibility == "eligible",
                opp.is_mathematically_profitable,
                opp.net_return_percent if opp.net_return_percent is not None else Decimal("-999999"),
            ),
            reverse=True,
        )
        return opportunities
