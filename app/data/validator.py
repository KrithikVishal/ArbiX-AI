"""Strict market data validation routines for ArbiX AI.

Invalid, stale, incomplete, duplicated, or inconsistent market data is
never silently accepted.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.data.models import MarketTicker, OrderBookSnapshot


class ValidationIssue(BaseModel):
    """Represents a single validation failure."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    field: str
    message: str


class ValidationResult(BaseModel):
    """Outcome of validating a market data payload or model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_valid: bool
    issues: tuple[ValidationIssue, ...] = Field(default_factory=tuple)

    @property
    def error_messages(self) -> list[str]:
        return [f"[{issue.code}] {issue.field}: {issue.message}" for issue in self.issues]


class MarketDataValidationError(ValueError):
    """Raised when strict market data validation fails."""

    def __init__(self, result: ValidationResult) -> None:
        self.result = result
        summary = "; ".join(result.error_messages) or "Unknown market data validation error."
        super().__init__(summary)


def _safe_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not dec.is_finite():
        return None
    return dec


def _parse_timestamp(value: Any) -> datetime | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value <= 0:
            return None
        ts_seconds = value / 1000.0 if value > 1e12 else float(value)
        return datetime.fromtimestamp(ts_seconds, tz=timezone.utc)
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        if cleaned.endswith("Z"):
            cleaned = f"{cleaned[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(cleaned)
        except ValueError:
            return None
    elif isinstance(value, datetime):
        dt = value
    else:
        return None

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return None
    return dt.astimezone(timezone.utc)


class MarketDataValidator:
    """Validates tickers, order books, raw payloads, and ticker batches."""

    def __init__(
        self,
        max_age_seconds: int = 15,
        max_future_skew_seconds: int = 2,
    ) -> None:
        if max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be positive.")
        if max_future_skew_seconds < 0:
            raise ValueError("max_future_skew_seconds cannot be negative.")
        self.max_age_seconds = max_age_seconds
        self.max_future_skew_seconds = max_future_skew_seconds

    def validate_timestamp(
        self,
        timestamp: Any,
        *,
        now: datetime | None = None,
        field: str = "timestamp",
    ) -> list[ValidationIssue]:
        """Validate timestamp existence, timezone awareness, staleness, and skew."""
        issues: list[ValidationIssue] = []
        ref_now = now.astimezone(timezone.utc) if now else datetime.now(timezone.utc)

        if timestamp is None:
            issues.append(
                ValidationIssue(
                    code="MISSING_TIMESTAMP",
                    field=field,
                    message="Timestamp is missing.",
                )
            )
            return issues

        parsed = _parse_timestamp(timestamp)
        if parsed is None:
            issues.append(
                ValidationIssue(
                    code="INVALID_TIMESTAMP",
                    field=field,
                    message="Timestamp is invalid or missing timezone info.",
                )
            )
            return issues

        age_seconds = (ref_now - parsed).total_seconds()
        if age_seconds > self.max_age_seconds:
            issues.append(
                ValidationIssue(
                    code="STALE_DATA",
                    field=field,
                    message=(
                        f"Market data is stale: age {age_seconds:.2f}s exceeds "
                        f"max allowed {self.max_age_seconds}s."
                    ),
                )
            )
        elif age_seconds < -self.max_future_skew_seconds:
            issues.append(
                ValidationIssue(
                    code="FUTURE_TIMESTAMP",
                    field=field,
                    message=(
                        f"Timestamp is {-age_seconds:.2f}s in the future "
                        f"(max skew {self.max_future_skew_seconds}s)."
                    ),
                )
            )
        return issues

    def validate_raw_ticker(
        self,
        payload: Mapping[str, Any],
        *,
        now: datetime | None = None,
    ) -> ValidationResult:
        """Validate a raw ticker dictionary before constructing MarketTicker."""
        issues: list[ValidationIssue] = []

        for required in ("exchange", "symbol"):
            val = payload.get(required)
            if not isinstance(val, str) or not val.strip():
                issues.append(
                    ValidationIssue(
                        code="MISSING_FIELD",
                        field=required,
                        message=f"Required field '{required}' is missing or empty.",
                    )
                )

        bid = _safe_decimal(payload.get("bid"))
        ask = _safe_decimal(payload.get("ask"))
        last = _safe_decimal(payload.get("last"))
        volume = _safe_decimal(payload.get("volume"))

        if payload.get("bid") is None:
            issues.append(
                ValidationIssue(code="MISSING_BID", field="bid", message="Bid price is missing.")
            )
        elif bid is None or bid <= Decimal("0"):
            issues.append(
                ValidationIssue(
                    code="INVALID_PRICE",
                    field="bid",
                    message=f"Bid price must be a finite positive number, got {payload.get('bid')!r}.",
                )
            )

        if payload.get("ask") is None:
            issues.append(
                ValidationIssue(code="MISSING_ASK", field="ask", message="Ask price is missing.")
            )
        elif ask is None or ask <= Decimal("0"):
            issues.append(
                ValidationIssue(
                    code="INVALID_PRICE",
                    field="ask",
                    message=f"Ask price must be a finite positive number, got {payload.get('ask')!r}.",
                )
            )

        if payload.get("last") is None:
            issues.append(
                ValidationIssue(
                    code="MISSING_FIELD",
                    field="last",
                    message="Last traded price is missing.",
                )
            )
        elif last is None or last <= Decimal("0"):
            issues.append(
                ValidationIssue(
                    code="INVALID_PRICE",
                    field="last",
                    message=f"Last price must be a finite positive number, got {payload.get('last')!r}.",
                )
            )

        if payload.get("volume") is None:
            issues.append(
                ValidationIssue(
                    code="MISSING_FIELD",
                    field="volume",
                    message="Volume is missing.",
                )
            )
        elif volume is None or volume < Decimal("0"):
            issues.append(
                ValidationIssue(
                    code="INVALID_VOLUME",
                    field="volume",
                    message=f"Volume must be a finite non-negative number, got {payload.get('volume')!r}.",
                )
            )

        if bid is not None and ask is not None and bid > Decimal("0") and ask > Decimal("0"):
            if ask < bid:
                issues.append(
                    ValidationIssue(
                        code="CROSSED_BOOK",
                        field="bid/ask",
                        message=f"Crossed ticker prices: ask ({ask}) < bid ({bid}).",
                    )
                )

        issues.extend(self.validate_timestamp(payload.get("timestamp"), now=now))
        return ValidationResult(is_valid=not issues, issues=tuple(issues))

    def validate_ticker(
        self,
        ticker: MarketTicker,
        *,
        now: datetime | None = None,
    ) -> ValidationResult:
        """Validate a MarketTicker instance for freshness and sanity."""
        issues: list[ValidationIssue] = []

        if ticker.bid <= Decimal("0"):
            issues.append(
                ValidationIssue(
                    code="INVALID_PRICE", field="bid", message="Bid must be positive."
                )
            )
        if ticker.ask <= Decimal("0"):
            issues.append(
                ValidationIssue(
                    code="INVALID_PRICE", field="ask", message="Ask must be positive."
                )
            )
        if ticker.ask < ticker.bid:
            issues.append(
                ValidationIssue(
                    code="CROSSED_BOOK",
                    field="bid/ask",
                    message=f"ask ({ticker.ask}) < bid ({ticker.bid}).",
                )
            )

        issues.extend(self.validate_timestamp(ticker.timestamp, now=now))
        return ValidationResult(is_valid=not issues, issues=tuple(issues))

    def validate_order_book(
        self,
        order_book: OrderBookSnapshot,
        *,
        now: datetime | None = None,
    ) -> ValidationResult:
        """Validate an OrderBookSnapshot for emptiness, staleness, duplicates, and ordering."""
        issues: list[ValidationIssue] = []

        if not order_book.bids:
            issues.append(
                ValidationIssue(
                    code="EMPTY_ORDER_BOOK",
                    field="bids",
                    message="Order book bids side is empty.",
                )
            )
        if not order_book.asks:
            issues.append(
                ValidationIssue(
                    code="EMPTY_ORDER_BOOK",
                    field="asks",
                    message="Order book asks side is empty.",
                )
            )

        # Duplicate price level detection
        bid_prices = [level.price for level in order_book.bids]
        ask_prices = [level.price for level in order_book.asks]

        if len(bid_prices) != len(set(bid_prices)):
            issues.append(
                ValidationIssue(
                    code="DUPLICATE_LEVEL",
                    field="bids",
                    message="Duplicate price levels detected on bids side.",
                )
            )
        if len(ask_prices) != len(set(ask_prices)):
            issues.append(
                ValidationIssue(
                    code="DUPLICATE_LEVEL",
                    field="asks",
                    message="Duplicate price levels detected on asks side.",
                )
            )

        # Price ordering consistency check (bids descending, asks ascending)
        if bid_prices != sorted(bid_prices, reverse=True):
            issues.append(
                ValidationIssue(
                    code="INCONSISTENT_ORDER",
                    field="bids",
                    message="Bids are not sorted in descending price order.",
                )
            )
        if ask_prices != sorted(ask_prices):
            issues.append(
                ValidationIssue(
                    code="INCONSISTENT_ORDER",
                    field="asks",
                    message="Asks are not sorted in ascending price order.",
                )
            )

        # Crossed book check
        if order_book.bids and order_book.asks:
            best_bid = max(bid_prices)
            best_ask = min(ask_prices)
            if best_bid >= best_ask:
                issues.append(
                    ValidationIssue(
                        code="CROSSED_BOOK",
                        field="bids/asks",
                        message=f"Crossed order book: best_bid ({best_bid}) >= best_ask ({best_ask}).",
                    )
                )

        issues.extend(self.validate_timestamp(order_book.timestamp, now=now))
        return ValidationResult(is_valid=not issues, issues=tuple(issues))

    def validate_ticker_batch(
        self,
        tickers: Sequence[MarketTicker],
        *,
        now: datetime | None = None,
    ) -> ValidationResult:
        """Validate a batch of tickers, detecting duplicates and conflicts."""
        issues: list[ValidationIssue] = []
        seen: dict[tuple[str, str, datetime], MarketTicker] = {}

        for index, ticker in enumerate(tickers):
            single = self.validate_ticker(ticker, now=now)
            for issue in single.issues:
                issues.append(
                    ValidationIssue(
                        code=issue.code,
                        field=f"tickers[{index}].{issue.field}",
                        message=issue.message,
                    )
                )

            key = (ticker.exchange, ticker.symbol, ticker.timestamp)
            if key in seen:
                existing = seen[key]
                if (
                    existing.bid != ticker.bid
                    or existing.ask != ticker.ask
                    or existing.last != ticker.last
                    or existing.volume != ticker.volume
                ):
                    issues.append(
                        ValidationIssue(
                            code="INCONSISTENT_DUPLICATE",
                            field=f"tickers[{index}]",
                            message=(
                                f"Conflicting duplicate ticker for {ticker.exchange} "
                                f"{ticker.symbol} at {ticker.timestamp.isoformat()}."
                            ),
                        )
                    )
                else:
                    issues.append(
                        ValidationIssue(
                            code="DUPLICATE_DATA",
                            field=f"tickers[{index}]",
                            message=(
                                f"Duplicate ticker for {ticker.exchange} "
                                f"{ticker.symbol} at {ticker.timestamp.isoformat()}."
                            ),
                        )
                    )
            else:
                seen[key] = ticker

        return ValidationResult(is_valid=not issues, issues=tuple(issues))

    def assert_valid_ticker(
        self,
        ticker: MarketTicker,
        *,
        now: datetime | None = None,
    ) -> MarketTicker:
        """Validate a ticker and raise MarketDataValidationError if invalid."""
        result = self.validate_ticker(ticker, now=now)
        if not result.is_valid:
            raise MarketDataValidationError(result)
        return ticker

    def assert_valid_order_book(
        self,
        order_book: OrderBookSnapshot,
        *,
        now: datetime | None = None,
    ) -> OrderBookSnapshot:
        """Validate an order book and raise MarketDataValidationError if invalid."""
        result = self.validate_order_book(order_book, now=now)
        if not result.is_valid:
            raise MarketDataValidationError(result)
        return order_book
