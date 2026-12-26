"""Portfolio balance, reservation, fill settlement, P&L, and reconciliation (Milestone 6.2).

Strict accounting guarantees:
- Completely separate from ``OrderBookMatcher`` (matching simulates fills only).
- All financial values use finite ``Decimal`` arithmetic (never binary floats).
- Balances are isolated per ``(exchange_id, currency)`` — funds are never
  duplicated across exchanges or assumed transferable.
- Every state mutation uses a working copy and commits atomically; if any
  validation or leg fails, the prior portfolio state remains untouched.
- Realized P&L uses average-cost basis in the position's ``quote_currency``.
- Unrealized P&L requires fresh executable valuation data (never treats missing
  prices as zero).
- Reconciliation replays ledger entries from zero and verifies exact equality
  with current ``(total, available, reserved)`` balances.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator

from app.data.models import OrderBookSnapshot, _normalize_utc_timestamp
from app.data.validator import MarketDataValidator
from app.risk.policy import _to_finite_decimal
from app.trading.exceptions import ExecutionValidationError
from app.trading.fees import parse_spot_symbol
from app.trading.models import PaperExecution, PaperFill, PaperOrder

LedgerEntryType = Literal[
    "initial_balance",
    "reserve",
    "release_reservation",
    "trade_debit",
    "trade_credit",
    "fee",
    "realized_pnl_adjustment",
]

ReconciliationStatus = Literal["reconciled", "failed"]


def _norm_exchange(value: str) -> str:
    if not isinstance(value, str):
        raise ExecutionValidationError(f"exchange_id must be a string, got {type(value).__name__}.")
    cleaned = value.strip().lower()
    if not cleaned:
        raise ExecutionValidationError("exchange_id cannot be empty.")
    return cleaned


def _norm_currency(value: str) -> str:
    if not isinstance(value, str):
        raise ExecutionValidationError(f"currency must be a string, got {type(value).__name__}.")
    cleaned = value.strip().upper()
    if not cleaned:
        raise ExecutionValidationError("currency cannot be empty.")
    return cleaned


def _norm_non_neg_decimal(value: object, field_name: str) -> Decimal:
    dec = _to_finite_decimal(value, field_name)
    if dec < Decimal("0"):
        raise ExecutionValidationError(f"{field_name} cannot be negative, got {dec}.")
    return dec


class PortfolioBalance(BaseModel):
    """Immutable balance record for a single ``(exchange_id, currency)`` pair."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    exchange_id: str = Field(..., min_length=1, max_length=64)
    currency: str = Field(..., min_length=1, max_length=16)
    total: Decimal = Field(..., description="total = available + reserved (>= 0).")
    available: Decimal = Field(..., description="Unreserved spendable balance (>= 0).")
    reserved: Decimal = Field(..., description="Balance reserved for active orders (>= 0).")
    updated_at: datetime = Field(..., description="Timezone-aware UTC update timestamp.")

    @field_validator("exchange_id")
    @classmethod
    def validate_exchange(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("exchange_id cannot be empty.")
        return cleaned

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("currency cannot be empty.")
        return cleaned

    @field_validator("total", "available", "reserved", mode="before")
    @classmethod
    def validate_amounts(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "amount")
        dec = _to_finite_decimal(value, field_name)
        if dec < Decimal("0"):
            raise ValueError(f"{field_name} cannot be negative, got {dec}.")
        return dec

    @field_validator("updated_at", mode="before")
    @classmethod
    def validate_updated_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)

    @model_validator(mode="after")
    def validate_balance_equation(self) -> "PortfolioBalance":
        if self.total != self.available + self.reserved:
            raise ValueError(
                f"Balance equation violated for {self.exchange_id}:{self.currency}: "
                f"total ({self.total}) != available ({self.available}) + reserved ({self.reserved})."
            )
        return self


class PortfolioLedgerEntry(BaseModel):
    """Immutable, auditable ledger entry recording a single portfolio movement."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    entry_id: str = Field(..., min_length=1, max_length=128)
    execution_id: str | None = None
    order_id: str | None = None
    fill_id: str | None = None
    exchange_id: str = Field(..., min_length=1, max_length=64)
    currency: str = Field(..., min_length=1, max_length=16)
    entry_type: LedgerEntryType
    amount: Decimal = Field(..., description="Finite Decimal amount for this ledger movement.")
    timestamp: datetime = Field(..., description="Timezone-aware UTC timestamp.")
    description: str = Field(default="", max_length=500)

    @field_validator("exchange_id")
    @classmethod
    def validate_exchange(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("exchange_id cannot be empty.")
        return cleaned

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("currency cannot be empty.")
        return cleaned

    @field_validator("amount", mode="before")
    @classmethod
    def validate_amount(cls, value: object) -> Decimal:
        return _to_finite_decimal(value, "amount")

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class Position(BaseModel):
    """Immutable spot position tracked independently per ``(exchange_id, symbol)``.

    Average-cost convention (all-in, no double-counting):
        - ``quantity`` is the **net** base quantity held after deducting
          base-denominated buy fees.
        - ``cost_basis`` is the actual quote currency spent on tracked buys.
        - ``average_entry_price = cost_basis / quantity`` represents the true
          breakeven price per net base unit held.
        - Base-denominated buy fees are recorded explicitly in
          ``total_buy_fees_base`` and ``total_buy_fees_quote_equivalent``
          without double-counting them into ``cost_basis``.
        - Sells exceeding the tracked spot ``quantity`` (e.g. pre-existing
          initial inventory) are recorded in ``untracked_sold_quantity`` and
          excluded from average-cost ``realized_pnl``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    exchange_id: str = Field(..., min_length=1, max_length=64)
    symbol: str = Field(..., min_length=3, max_length=64)
    base_currency: str = Field(..., min_length=1, max_length=16)
    quote_currency: str = Field(..., min_length=1, max_length=16)
    quantity: Decimal = Field(..., ge=Decimal("0"))
    average_entry_price: Decimal = Field(..., ge=Decimal("0"))
    cost_basis: Decimal = Field(..., ge=Decimal("0"))
    gross_quantity_acquired: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    total_buy_fees_base: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    total_buy_fees_quote_equivalent: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    untracked_sold_quantity: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    realized_pnl: Decimal = Field(default=Decimal("0"))
    unrealized_pnl: Decimal | None = Field(default=None)
    updated_at: datetime

    @field_validator("exchange_id")
    @classmethod
    def validate_exchange(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("symbol", "base_currency", "quote_currency")
    @classmethod
    def validate_upper(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator(
        "quantity",
        "average_entry_price",
        "cost_basis",
        "gross_quantity_acquired",
        "total_buy_fees_base",
        "total_buy_fees_quote_equivalent",
        "untracked_sold_quantity",
        "realized_pnl",
        mode="before",
    )
    @classmethod
    def validate_finite(cls, value: object, info: object) -> Decimal:
        return _to_finite_decimal(value, getattr(info, "field_name", "value"))

    @field_validator("unrealized_pnl", mode="before")
    @classmethod
    def validate_unrealized(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _to_finite_decimal(value, "unrealized_pnl")

    @field_validator("updated_at", mode="before")
    @classmethod
    def validate_updated_at(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)


class PortfolioState(BaseModel):
    """Deeply immutable snapshot of portfolio balances, equity, and P&L."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        arbitrary_types_allowed=True,
    )

    portfolio_id: str = Field(..., min_length=1, max_length=128)
    balances: MappingProxyType[str, PortfolioBalance] = Field(
        ...,
        description="Read-only mapping keyed by normalized 'exchange_id:CURRENCY'.",
    )
    total_equity: MappingProxyType[str, Decimal] = Field(
        ...,
        description="Per-currency total balances across exchanges (never mixes currencies).",
    )
    realized_pnl: MappingProxyType[str, Decimal] = Field(
        ...,
        description="Per-currency realized P&L across closed/reduced positions.",
    )
    unrealized_pnl: MappingProxyType[str, Decimal] | None = Field(
        default=None,
        description="Per-currency unrealized P&L, or None if valuation data is unavailable.",
    )
    created_at: datetime
    updated_at: datetime

    @field_validator("balances", mode="before")
    @classmethod
    def validate_balances_map(cls, value: object) -> MappingProxyType[str, PortfolioBalance]:
        if not isinstance(value, Mapping):
            raise ValueError("balances must be a mapping of key to PortfolioBalance.")
        normalized: dict[str, PortfolioBalance] = {}
        seen_pairs: set[tuple[str, str]] = set()
        for raw_key, bal in value.items():
            if not isinstance(bal, PortfolioBalance):
                raise ValueError(f"Expected PortfolioBalance, got {type(bal).__name__}.")
            pair = (bal.exchange_id, bal.currency)
            canonical_key = f"{bal.exchange_id}:{bal.currency}"
            if pair in seen_pairs or canonical_key in normalized:
                raise ValueError(
                    f"Duplicate normalized balance key detected: '{canonical_key}'."
                )
            if isinstance(raw_key, str) and raw_key.strip() != canonical_key:
                # Enforce consistent normalized key format
                raw_norm = raw_key.strip()
                if raw_norm.lower() != canonical_key.lower():
                    raise ValueError(
                        f"Balance map key '{raw_key}' does not match '{canonical_key}'."
                    )
            seen_pairs.add(pair)
            normalized[canonical_key] = bal
        return MappingProxyType(normalized)

    @field_validator("total_equity", "realized_pnl", mode="before")
    @classmethod
    def validate_decimal_map(
        cls, value: object, info: object
    ) -> MappingProxyType[str, Decimal]:
        field_name = getattr(info, "field_name", "map")
        if not isinstance(value, Mapping):
            raise ValueError(f"{field_name} must be a mapping.")
        out: dict[str, Decimal] = {}
        for k, v in value.items():
            ccy = str(k).strip().upper()
            if not ccy or ccy in out:
                raise ValueError(f"Invalid or duplicate currency key '{k}' in {field_name}.")
            out[ccy] = _to_finite_decimal(v, f"{field_name}[{ccy}]")
        return MappingProxyType(out)

    @field_validator("unrealized_pnl", mode="before")
    @classmethod
    def validate_optional_decimal_map(
        cls, value: object
    ) -> MappingProxyType[str, Decimal] | None:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("unrealized_pnl must be a mapping or None.")
        out: dict[str, Decimal] = {}
        for k, v in value.items():
            ccy = str(k).strip().upper()
            if not ccy or ccy in out:
                raise ValueError(f"Invalid or duplicate currency key '{k}' in unrealized_pnl.")
            out[ccy] = _to_finite_decimal(v, f"unrealized_pnl[{ccy}]")
        return MappingProxyType(out)

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def validate_timestamps(cls, value: object) -> datetime:
        return _normalize_utc_timestamp(value)

    @field_serializer("balances")
    def serialize_balances(self, value: MappingProxyType[str, PortfolioBalance]) -> dict[str, PortfolioBalance]:
        return dict(value)

    @field_serializer("total_equity", "realized_pnl")
    def serialize_decimal_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)

    @field_serializer("unrealized_pnl")
    def serialize_unrealized(
        self, value: MappingProxyType[str, Decimal] | None
    ) -> dict[str, Decimal] | None:
        return dict(value) if value is not None else None


class PortfolioReconciliationReport(BaseModel):
    """Immutable outcome of auditing balances against ledger entries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_reconciled: bool
    issues: tuple[str, ...] = ()
    checked_at: datetime


class PortfolioSummary(BaseModel):
    """Deeply immutable reporting view of portfolio state and execution metrics."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    portfolio_id: str
    initial_balances: MappingProxyType[str, Decimal]
    current_balances: MappingProxyType[str, Decimal]
    available_balances: MappingProxyType[str, Decimal]
    reserved_balances: MappingProxyType[str, Decimal]
    total_fees_by_currency: MappingProxyType[str, Decimal]
    realized_pnl_by_currency: MappingProxyType[str, Decimal]
    unrealized_pnl_by_currency: MappingProxyType[str, Decimal] | None
    position_quantities: MappingProxyType[str, Decimal]
    reconciliation_status: ReconciliationStatus

    @field_serializer(
        "initial_balances",
        "current_balances",
        "available_balances",
        "reserved_balances",
        "total_fees_by_currency",
        "realized_pnl_by_currency",
        "position_quantities",
    )
    def serialize_maps(self, value: MappingProxyType[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)

    @field_serializer("unrealized_pnl_by_currency")
    def serialize_opt_map(
        self, value: MappingProxyType[str, Decimal] | None
    ) -> dict[str, Decimal] | None:
        return dict(value) if value is not None else None


class PortfolioLedger:
    """Atomic, auditable spot portfolio ledger isolated per exchange and currency."""

    def __init__(
        self,
        portfolio_id: str,
        initial_balances: Mapping[str, Mapping[str, object]],
        *,
        created_at: datetime | None = None,
    ) -> None:
        cleaned_id = portfolio_id.strip() if isinstance(portfolio_id, str) else ""
        if not cleaned_id:
            raise ExecutionValidationError("portfolio_id cannot be empty.")
        if not isinstance(initial_balances, Mapping):
            raise ExecutionValidationError(
                "initial_balances must be a mapping of exchange_id -> {currency: amount}."
            )

        ts = (
            _normalize_utc_timestamp(created_at)
            if created_at is not None
            else datetime.now(timezone.utc)
        )

        self._portfolio_id = cleaned_id
        self._created_at = ts
        self._updated_at = ts
        self._balances: dict[tuple[str, str], PortfolioBalance] = {}
        self._initial_balances: dict[tuple[str, str], Decimal] = {}
        self._positions: dict[tuple[str, str], Position] = {}
        self._reservations: dict[str, tuple[str, str, Decimal]] = {}  # order_id -> (ex, ccy, remaining)
        self._entries: list[PortfolioLedgerEntry] = []
        self._entry_ids: set[str] = set()
        self._settled_fill_ids: set[str] = set()
        self._entry_seq = 0

        seen_exchanges: set[str] = set()
        for raw_ex, asset_map in initial_balances.items():
            ex = _norm_exchange(raw_ex)
            if ex in seen_exchanges:
                raise ExecutionValidationError(
                    f"DUPLICATE_EXCHANGE_BALANCE: duplicate normalized exchange '{ex}'."
                )
            seen_exchanges.add(ex)

            if not isinstance(asset_map, Mapping):
                raise ExecutionValidationError(
                    f"Balances for exchange '{ex}' must be a mapping of currency -> amount."
                )

            seen_currencies: set[str] = set()
            for raw_ccy, raw_amount in asset_map.items():
                ccy = _norm_currency(raw_ccy)
                if ccy in seen_currencies:
                    raise ExecutionValidationError(
                        f"DUPLICATE_CURRENCY_BALANCE: duplicate normalized currency '{ccy}' "
                        f"on exchange '{ex}'."
                    )
                seen_currencies.add(ccy)

                amount = _norm_non_neg_decimal(raw_amount, f"initial_balances[{ex}][{ccy}]")
                key = (ex, ccy)
                self._initial_balances[key] = amount
                self._balances[key] = PortfolioBalance(
                    exchange_id=ex,
                    currency=ccy,
                    total=amount,
                    available=amount,
                    reserved=Decimal("0"),
                    updated_at=ts,
                )
                if amount > Decimal("0"):
                    self._entry_seq += 1
                    entry_id = f"{cleaned_id}-entry-{self._entry_seq}"
                    self._entries.append(
                        PortfolioLedgerEntry(
                            entry_id=entry_id,
                            exchange_id=ex,
                            currency=ccy,
                            entry_type="initial_balance",
                            amount=amount,
                            timestamp=ts,
                            description=f"Initial allocation on {ex} in {ccy}",
                        )
                    )
                    self._entry_ids.add(entry_id)

    @property
    def portfolio_id(self) -> str:
        return self._portfolio_id

    @property
    def entries(self) -> tuple[PortfolioLedgerEntry, ...]:
        return tuple(self._entries)

    @property
    def positions(self) -> MappingProxyType[str, Position]:
        return MappingProxyType(
            {f"{ex}:{sym}": pos for (ex, sym), pos in self._positions.items()}
        )

    def get_balance(self, exchange_id: str, currency: str) -> PortfolioBalance | None:
        return self._balances.get((_norm_exchange(exchange_id), _norm_currency(currency)))

    def get_reserved_amount(self, order_id: str) -> Decimal:
        rec = self._reservations.get(order_id)
        return rec[2] if rec is not None else Decimal("0")

    def _next_entry_id(self, seq_state: list[int]) -> str:
        seq_state[0] += 1
        return f"{self._portfolio_id}-entry-{seq_state[0]}"

    def reserve_for_order(
        self,
        order: PaperOrder,
        *,
        estimated_price: Decimal,
        fee_rate: Decimal,
        slippage_buffer_percent: Decimal = Decimal("0"),
        execution_id: str,
        timestamp: datetime,
    ) -> Decimal:
        """Reserve required quote (buy) or base (sell) funds on ``order.exchange_id``."""
        ts = _normalize_utc_timestamp(timestamp)
        price = _to_finite_decimal(estimated_price, "estimated_price")
        if price <= Decimal("0"):
            raise ExecutionValidationError(f"estimated_price must be > 0, got {price}.")
        rate = _to_finite_decimal(fee_rate, "fee_rate")
        if rate < Decimal("0") or rate >= Decimal("1"):
            raise ExecutionValidationError(f"fee_rate must be in [0, 1), got {rate}.")
        buf = _to_finite_decimal(slippage_buffer_percent, "slippage_buffer_percent")
        if buf < Decimal("0") or buf > Decimal("100"):
            raise ExecutionValidationError(
                f"slippage_buffer_percent must be in [0, 100], got {buf}."
            )
        if order.order_id in self._reservations:
            raise ExecutionValidationError(
                f"DUPLICATE_RESERVATION: order '{order.order_id}' already holds a reservation."
            )

        base, quote = parse_spot_symbol(order.symbol)
        if order.side == "buy":
            ccy = quote
            required = (
                order.requested_quantity
                * price
                * (Decimal("1") + buf / Decimal("100"))
            )
        else:
            ccy = base
            required = order.requested_quantity

        key = (order.exchange_id, ccy)
        bal = self._balances.get(key)
        if bal is None or bal.available < required:
            avail = bal.available if bal is not None else Decimal("0")
            raise ExecutionValidationError(
                f"INSUFFICIENT_BALANCE: cannot reserve {required} {ccy} on "
                f"{order.exchange_id} (available={avail})."
            )

        updated_bal = bal.model_copy(
            update={
                "available": bal.available - required,
                "reserved": bal.reserved + required,
                "updated_at": ts,
            }
        )
        seq_state = [self._entry_seq]
        entry_id = self._next_entry_id(seq_state)
        entry = PortfolioLedgerEntry(
            entry_id=entry_id,
            execution_id=execution_id,
            order_id=order.order_id,
            exchange_id=order.exchange_id,
            currency=ccy,
            entry_type="reserve",
            amount=required,
            timestamp=ts,
            description=f"Reserve {required} {ccy} for {order.side} {order.symbol}",
        )

        # Commit
        self._balances[key] = updated_bal
        self._reservations[order.order_id] = (order.exchange_id, ccy, required)
        self._entries.append(entry)
        self._entry_ids.add(entry_id)
        self._entry_seq = seq_state[0]
        self._updated_at = ts
        return required

    def release_reservation(
        self,
        order_id: str,
        *,
        execution_id: str,
        timestamp: datetime,
        amount: Decimal | None = None,
    ) -> Decimal:
        """Release reserved funds back to available balance for ``order_id``."""
        ts = _normalize_utc_timestamp(timestamp)
        rec = self._reservations.get(order_id)
        if rec is None:
            return Decimal("0")
        ex, ccy, reserved_remaining = rec
        release_amt = reserved_remaining if amount is None else _norm_non_neg_decimal(amount, "release_amount")
        if release_amt > reserved_remaining:
            raise ExecutionValidationError(
                f"Cannot release {release_amt} {ccy} for order '{order_id}'; "
                f"only {reserved_remaining} reserved."
            )
        if release_amt == Decimal("0"):
            return Decimal("0")

        key = (ex, ccy)
        bal = self._balances[key]
        self._balances[key] = bal.model_copy(
            update={
                "available": bal.available + release_amt,
                "reserved": bal.reserved - release_amt,
                "updated_at": ts,
            }
        )
        new_remaining = reserved_remaining - release_amt
        if new_remaining == Decimal("0"):
            del self._reservations[order_id]
        else:
            self._reservations[order_id] = (ex, ccy, new_remaining)

        self._entry_seq += 1
        entry_id = f"{self._portfolio_id}-entry-{self._entry_seq}"
        self._entries.append(
            PortfolioLedgerEntry(
                entry_id=entry_id,
                execution_id=execution_id,
                order_id=order_id,
                exchange_id=ex,
                currency=ccy,
                entry_type="release_reservation",
                amount=release_amt,
                timestamp=ts,
                description=f"Release {release_amt} {ccy} reservation for {order_id}",
            )
        )
        self._entry_ids.add(entry_id)
        self._updated_at = ts
        return release_amt

    def settle_execution(
        self,
        execution: PaperExecution,
        *,
        timestamp: datetime | None = None,
    ) -> PortfolioState:
        """Atomically settle every fill in ``execution`` and release unused reservations.

        Builds a complete working copy first; if any fill fails validation or
        any balance would go negative, no mutation is committed.
        """
        ts = (
            _normalize_utc_timestamp(timestamp)
            if timestamp is not None
            else (execution.completed_at or execution.started_at)
        )

        # Working copies for atomic commit
        work_balances = dict(self._balances)
        work_positions = dict(self._positions)
        work_reservations = dict(self._reservations)
        work_entries: list[PortfolioLedgerEntry] = []
        work_entry_ids = set(self._entry_ids)
        work_settled_fills = set(self._settled_fill_ids)
        seq_state = [self._entry_seq]

        def _get_or_init_balance(ex: str, ccy: str) -> PortfolioBalance:
            key = (ex, ccy)
            bal = work_balances.get(key)
            if bal is None:
                bal = PortfolioBalance(
                    exchange_id=ex,
                    currency=ccy,
                    total=Decimal("0"),
                    available=Decimal("0"),
                    reserved=Decimal("0"),
                    updated_at=ts,
                )
            return bal

        def _append_entry(
            *,
            entry_type: LedgerEntryType,
            exchange_id: str,
            currency: str,
            amount: Decimal,
            order_id: str | None = None,
            fill_id: str | None = None,
            description: str = "",
        ) -> None:
            entry_id = self._next_entry_id(seq_state)
            if entry_id in work_entry_ids:
                raise ExecutionValidationError(f"DUPLICATE_LEDGER_ENTRY: '{entry_id}'.")
            work_entry_ids.add(entry_id)
            work_entries.append(
                PortfolioLedgerEntry(
                    entry_id=entry_id,
                    execution_id=execution.execution_id,
                    order_id=order_id,
                    fill_id=fill_id,
                    exchange_id=exchange_id,
                    currency=currency,
                    entry_type=entry_type,
                    amount=amount,
                    timestamp=ts,
                    description=description,
                )
            )

        def _consume_reservation(order_id: str, ex: str, ccy: str, debit_needed: Decimal) -> None:
            rec = work_reservations.get(order_id)
            if rec is None:
                return
            r_ex, r_ccy, r_amt = rec
            if r_ex != ex or r_ccy != ccy or r_amt <= Decimal("0"):
                return
            release_amt = r_amt if r_amt < debit_needed else debit_needed
            key = (ex, ccy)
            bal = _get_or_init_balance(ex, ccy)
            work_balances[key] = bal.model_copy(
                update={
                    "available": bal.available + release_amt,
                    "reserved": bal.reserved - release_amt,
                    "updated_at": ts,
                }
            )
            rem = r_amt - release_amt
            if rem == Decimal("0"):
                del work_reservations[order_id]
            else:
                work_reservations[order_id] = (r_ex, r_ccy, rem)
            _append_entry(
                entry_type="release_reservation",
                exchange_id=ex,
                currency=ccy,
                amount=release_amt,
                order_id=order_id,
                description=f"Release {release_amt} {ccy} for fill settlement",
            )

        for fill in execution.fills:
            if fill.fill_id in work_settled_fills:
                raise ExecutionValidationError(
                    f"DUPLICATE_FILL_SETTLEMENT: fill '{fill.fill_id}' is already settled."
                )

            base, quote = parse_spot_symbol(fill.symbol)
            expected_fee_ccy = base if fill.side == "buy" else quote
            if fill.fee_currency != expected_fee_ccy:
                raise ExecutionValidationError(
                    f"UNSUPPORTED_FEE_CURRENCY: fill '{fill.fill_id}' has fee_currency "
                    f"'{fill.fee_currency}', expected '{expected_fee_ccy}' for spot {fill.side}."
                )

            notional = fill.filled_quantity * fill.fill_price
            ex = fill.exchange_id

            if fill.side == "buy":
                _consume_reservation(fill.order_id, ex, quote, notional)
                quote_bal = _get_or_init_balance(ex, quote)
                if quote_bal.available < notional:
                    raise ExecutionValidationError(
                        f"INSUFFICIENT_BALANCE: cannot debit {notional} {quote} on {ex} "
                        f"for fill '{fill.fill_id}' (available={quote_bal.available})."
                    )
                work_balances[(ex, quote)] = quote_bal.model_copy(
                    update={
                        "total": quote_bal.total - notional,
                        "available": quote_bal.available - notional,
                        "updated_at": ts,
                    }
                )
                _append_entry(
                    entry_type="trade_debit",
                    exchange_id=ex,
                    currency=quote,
                    amount=-notional,
                    order_id=fill.order_id,
                    fill_id=fill.fill_id,
                    description=f"Buy debit {notional} {quote} for {fill.symbol}",
                )

                # Credit base gross, then debit base fee (applied exactly once)
                base_bal = _get_or_init_balance(ex, base)
                work_balances[(ex, base)] = base_bal.model_copy(
                    update={
                        "total": base_bal.total + fill.filled_quantity,
                        "available": base_bal.available + fill.filled_quantity,
                        "updated_at": ts,
                    }
                )
                _append_entry(
                    entry_type="trade_credit",
                    exchange_id=ex,
                    currency=base,
                    amount=fill.filled_quantity,
                    order_id=fill.order_id,
                    fill_id=fill.fill_id,
                    description=f"Buy credit {fill.filled_quantity} {base} for {fill.symbol}",
                )

                if fill.fee_amount > Decimal("0"):
                    base_after = _get_or_init_balance(ex, base)
                    if base_after.available < fill.fee_amount:
                        raise ExecutionValidationError(
                            f"INSUFFICIENT_BALANCE: cannot settle fee {fill.fee_amount} {base} "
                            f"on {ex} for fill '{fill.fill_id}'."
                        )
                    work_balances[(ex, base)] = base_after.model_copy(
                        update={
                            "total": base_after.total - fill.fee_amount,
                            "available": base_after.available - fill.fee_amount,
                            "updated_at": ts,
                        }
                    )
                    _append_entry(
                        entry_type="fee",
                        exchange_id=ex,
                        currency=base,
                        amount=-fill.fee_amount,
                        order_id=fill.order_id,
                        fill_id=fill.fill_id,
                        description=f"Buy taker fee {fill.fee_amount} {base}",
                    )

                # Update average-cost position (all-in net acquired quantity, no double-counting)
                if fill.fee_amount >= fill.filled_quantity:
                    raise ExecutionValidationError(
                        f"INVALID_BUY_FEE: buy fee ({fill.fee_amount} {base}) must be strictly "
                        f"less than filled_quantity ({fill.filled_quantity} {base}) for fill '{fill.fill_id}'."
                    )
                pos_key = (ex, fill.symbol)
                existing_pos = work_positions.get(pos_key)
                net_base = fill.filled_quantity - fill.fee_amount
                buy_fee_quote_equiv = fill.fee_amount * fill.fill_price
                if existing_pos is None:
                    new_qty = net_base
                    new_cost = notional
                    new_gross = fill.filled_quantity
                    new_fees_base = fill.fee_amount
                    new_fees_quote = buy_fee_quote_equiv
                    new_untracked = Decimal("0")
                    new_realized = Decimal("0")
                else:
                    new_qty = existing_pos.quantity + net_base
                    new_cost = existing_pos.cost_basis + notional
                    new_gross = existing_pos.gross_quantity_acquired + fill.filled_quantity
                    new_fees_base = existing_pos.total_buy_fees_base + fill.fee_amount
                    new_fees_quote = (
                        existing_pos.total_buy_fees_quote_equivalent + buy_fee_quote_equiv
                    )
                    new_untracked = existing_pos.untracked_sold_quantity
                    new_realized = existing_pos.realized_pnl
                new_avg = new_cost / new_qty if new_qty > Decimal("0") else Decimal("0")
                work_positions[pos_key] = Position(
                    exchange_id=ex,
                    symbol=fill.symbol,
                    base_currency=base,
                    quote_currency=quote,
                    quantity=new_qty,
                    average_entry_price=new_avg,
                    cost_basis=new_cost,
                    gross_quantity_acquired=new_gross,
                    total_buy_fees_base=new_fees_base,
                    total_buy_fees_quote_equivalent=new_fees_quote,
                    untracked_sold_quantity=new_untracked,
                    realized_pnl=new_realized,
                    unrealized_pnl=None,
                    updated_at=ts,
                )

            else:
                # Sell fill
                _consume_reservation(fill.order_id, ex, base, fill.filled_quantity)
                base_bal = _get_or_init_balance(ex, base)
                if base_bal.available < fill.filled_quantity:
                    raise ExecutionValidationError(
                        f"INSUFFICIENT_BALANCE: cannot debit {fill.filled_quantity} {base} "
                        f"on {ex} for fill '{fill.fill_id}' (available={base_bal.available})."
                    )
                work_balances[(ex, base)] = base_bal.model_copy(
                    update={
                        "total": base_bal.total - fill.filled_quantity,
                        "available": base_bal.available - fill.filled_quantity,
                        "updated_at": ts,
                    }
                )
                _append_entry(
                    entry_type="trade_debit",
                    exchange_id=ex,
                    currency=base,
                    amount=-fill.filled_quantity,
                    order_id=fill.order_id,
                    fill_id=fill.fill_id,
                    description=f"Sell debit {fill.filled_quantity} {base} for {fill.symbol}",
                )

                quote_bal = _get_or_init_balance(ex, quote)
                work_balances[(ex, quote)] = quote_bal.model_copy(
                    update={
                        "total": quote_bal.total + notional,
                        "available": quote_bal.available + notional,
                        "updated_at": ts,
                    }
                )
                _append_entry(
                    entry_type="trade_credit",
                    exchange_id=ex,
                    currency=quote,
                    amount=notional,
                    order_id=fill.order_id,
                    fill_id=fill.fill_id,
                    description=f"Sell credit {notional} {quote} for {fill.symbol}",
                )

                if fill.fee_amount > Decimal("0"):
                    quote_after = _get_or_init_balance(ex, quote)
                    if quote_after.available < fill.fee_amount:
                        raise ExecutionValidationError(
                            f"INSUFFICIENT_BALANCE: cannot settle fee {fill.fee_amount} {quote} "
                            f"on {ex} for fill '{fill.fill_id}'."
                        )
                    work_balances[(ex, quote)] = quote_after.model_copy(
                        update={
                            "total": quote_after.total - fill.fee_amount,
                            "available": quote_after.available - fill.fee_amount,
                            "updated_at": ts,
                        }
                    )
                    _append_entry(
                        entry_type="fee",
                        exchange_id=ex,
                        currency=quote,
                        amount=-fill.fee_amount,
                        order_id=fill.order_id,
                        fill_id=fill.fill_id,
                        description=f"Sell taker fee {fill.fee_amount} {quote}",
                    )

                # Update position and realized P&L (average-cost basis).
                # Any quantity sold beyond the tracked spot position is explicitly
                # recorded in untracked_sold_quantity and excluded from realized P&L.
                pos_key = (ex, fill.symbol)
                existing_pos = work_positions.get(pos_key)
                tracked_qty = existing_pos.quantity if existing_pos is not None else Decimal("0")
                closed_qty = (
                    fill.filled_quantity if fill.filled_quantity < tracked_qty else tracked_qty
                )
                excess_qty = fill.filled_quantity - closed_qty

                if existing_pos is not None and closed_qty > Decimal("0"):
                    cost_removed = closed_qty * existing_pos.average_entry_price
                    net_proceeds_for_closed = (notional - fill.fee_amount) * (
                        closed_qty / fill.filled_quantity
                    )
                    pnl_delta = net_proceeds_for_closed - cost_removed
                    new_qty = existing_pos.quantity - closed_qty
                    new_cost = (
                        Decimal("0")
                        if new_qty == Decimal("0")
                        else existing_pos.cost_basis - cost_removed
                    )
                    new_avg = (
                        new_cost / new_qty if new_qty > Decimal("0") else Decimal("0")
                    )
                    work_positions[pos_key] = Position(
                        exchange_id=ex,
                        symbol=fill.symbol,
                        base_currency=base,
                        quote_currency=quote,
                        quantity=new_qty,
                        average_entry_price=new_avg,
                        cost_basis=new_cost,
                        gross_quantity_acquired=existing_pos.gross_quantity_acquired,
                        total_buy_fees_base=existing_pos.total_buy_fees_base,
                        total_buy_fees_quote_equivalent=existing_pos.total_buy_fees_quote_equivalent,
                        untracked_sold_quantity=existing_pos.untracked_sold_quantity + excess_qty,
                        realized_pnl=existing_pos.realized_pnl + pnl_delta,
                        unrealized_pnl=None,
                        updated_at=ts,
                    )
                    _append_entry(
                        entry_type="realized_pnl_adjustment",
                        exchange_id=ex,
                        currency=quote,
                        amount=pnl_delta,
                        order_id=fill.order_id,
                        fill_id=fill.fill_id,
                        description=(
                            f"Realized P&L (avg cost) for {closed_qty} {base} of {fill.symbol}"
                        ),
                    )
                elif excess_qty > Decimal("0"):
                    # No tracked long quantity to close: record excess explicitly without
                    # fabricating an average-cost realized P&L entry.
                    if existing_pos is None:
                        work_positions[pos_key] = Position(
                            exchange_id=ex,
                            symbol=fill.symbol,
                            base_currency=base,
                            quote_currency=quote,
                            quantity=Decimal("0"),
                            average_entry_price=Decimal("0"),
                            cost_basis=Decimal("0"),
                            untracked_sold_quantity=excess_qty,
                            realized_pnl=Decimal("0"),
                            unrealized_pnl=None,
                            updated_at=ts,
                        )
                    else:
                        work_positions[pos_key] = existing_pos.model_copy(
                            update={
                                "untracked_sold_quantity": existing_pos.untracked_sold_quantity + excess_qty,
                                "unrealized_pnl": None,
                                "updated_at": ts,
                            }
                        )

            work_settled_fills.add(fill.fill_id)

        # Release any remaining unused reservations for orders in this execution
        for order in execution.orders:
            rec = work_reservations.get(order.order_id)
            if rec is not None:
                r_ex, r_ccy, r_amt = rec
                if r_amt > Decimal("0"):
                    bal = _get_or_init_balance(r_ex, r_ccy)
                    work_balances[(r_ex, r_ccy)] = bal.model_copy(
                        update={
                            "available": bal.available + r_amt,
                            "reserved": bal.reserved - r_amt,
                            "updated_at": ts,
                        }
                    )
                    _append_entry(
                        entry_type="release_reservation",
                        exchange_id=r_ex,
                        currency=r_ccy,
                        amount=r_amt,
                        order_id=order.order_id,
                        description=f"Release unused reservation for order {order.order_id}",
                    )
                del work_reservations[order.order_id]

        # Final invariant verification before atomic commit
        for (ex, ccy), bal in work_balances.items():
            if bal.total < Decimal("0") or bal.available < Decimal("0") or bal.reserved < Decimal("0"):
                raise ExecutionValidationError(
                    f"Negative balance invariant violated for {ex}:{ccy}."
                )
            if bal.total != bal.available + bal.reserved:
                raise ExecutionValidationError(
                    f"Balance equation violated for {ex}:{ccy}."
                )

        # Atomic commit
        self._balances = work_balances
        self._positions = work_positions
        self._reservations = work_reservations
        self._entries.extend(work_entries)
        self._entry_ids = work_entry_ids
        self._settled_fill_ids = work_settled_fills
        self._entry_seq = seq_state[0]
        self._updated_at = ts

        return self.snapshot(now=ts)

    def calculate_unrealized_pnl(
        self,
        order_books: Sequence[OrderBookSnapshot],
        *,
        max_age_seconds: int = 15,
        now: datetime,
    ) -> dict[str, Decimal]:
        """Compute per-quote-currency unrealized P&L using fresh best-bid prices.

        Raises ``ExecutionValidationError`` if any open position lacks fresh
        valuation data (never treats missing prices as zero).
        """
        ref_now = _normalize_utc_timestamp(now)
        validator = MarketDataValidator(max_age_seconds=max_age_seconds)
        books_by_key: dict[tuple[str, str], OrderBookSnapshot] = {}
        for book in order_books:
            key = (book.exchange.strip().lower(), book.symbol.strip().upper())
            if key in books_by_key:
                raise ExecutionValidationError(
                    f"DUPLICATE_VALUATION_BOOK: duplicate book for {key[0]} {key[1]}."
                )
            books_by_key[key] = book

        unrealized_by_ccy: dict[str, Decimal] = {}
        for (ex, sym), pos in self._positions.items():
            if pos.quantity <= Decimal("0"):
                continue
            book = books_by_key.get((ex, sym))
            if book is None:
                raise ExecutionValidationError(
                    f"MISSING_VALUATION_PRICE: no order book for open position {ex} {sym}."
                )
            validation = validator.validate_order_book(book, now=ref_now)
            if not validation.is_valid:
                raise ExecutionValidationError(
                    f"STALE_VALUATION_DATA ({ex} {sym}): {'; '.join(validation.error_messages)}"
                )
            best_bid = book.best_bid
            if best_bid is None or best_bid <= Decimal("0"):
                raise ExecutionValidationError(
                    f"MISSING_VALUATION_PRICE: no valid best bid for {ex} {sym}."
                )
            pnl = (best_bid * pos.quantity) - pos.cost_basis
            unrealized_by_ccy[pos.quote_currency] = (
                unrealized_by_ccy.get(pos.quote_currency, Decimal("0")) + pnl
            )
        return unrealized_by_ccy

    def snapshot(
        self,
        *,
        valuation_books: Sequence[OrderBookSnapshot] | None = None,
        max_age_seconds: int = 15,
        now: datetime | None = None,
    ) -> PortfolioState:
        """Return a deeply immutable ``PortfolioState`` snapshot."""
        ts = (
            _normalize_utc_timestamp(now)
            if now is not None
            else self._updated_at
        )
        balances_map = {
            f"{ex}:{ccy}": bal for (ex, ccy), bal in self._balances.items()
        }
        total_equity: dict[str, Decimal] = {}
        for (_ex, ccy), bal in self._balances.items():
            total_equity[ccy] = total_equity.get(ccy, Decimal("0")) + bal.total

        realized_by_ccy: dict[str, Decimal] = {}
        for pos in self._positions.values():
            realized_by_ccy[pos.quote_currency] = (
                realized_by_ccy.get(pos.quote_currency, Decimal("0")) + pos.realized_pnl
            )

        unrealized_map: dict[str, Decimal] | None = None
        if valuation_books is not None:
            unrealized_map = self.calculate_unrealized_pnl(
                valuation_books, max_age_seconds=max_age_seconds, now=ts
            )

        return PortfolioState(
            portfolio_id=self._portfolio_id,
            balances=balances_map,
            total_equity=total_equity,
            realized_pnl=realized_by_ccy,
            unrealized_pnl=unrealized_map,
            created_at=self._created_at,
            updated_at=self._updated_at,
        )

    def reconcile(self, *, checked_at: datetime | None = None) -> PortfolioReconciliationReport:
        """Replay ledger entries from zero and verify balances, reservations, fills, sequence, and positions."""
        ts = (
            _normalize_utc_timestamp(checked_at)
            if checked_at is not None
            else datetime.now(timezone.utc)
        )
        issues: list[str] = []

        if self._entry_seq < 0:
            issues.append(f"INVALID_ENTRY_SEQUENCE: entry_seq ({self._entry_seq}) cannot be negative.")
        if self._entry_seq < len(self._entries):
            issues.append(
                f"INVALID_ENTRY_SEQUENCE: entry_seq ({self._entry_seq}) is less than "
                f"ledger entry count ({len(self._entries)})."
            )

        entry_prefix = f"{self._portfolio_id}-entry-"
        seen_entry_ids: set[str] = set()
        seen_fill_debits: set[str] = set()
        ledger_fill_ids: set[str] = set()
        replayed_total: dict[tuple[str, str], Decimal] = {}
        replayed_available: dict[tuple[str, str], Decimal] = {}
        replayed_reserved: dict[tuple[str, str], Decimal] = {}
        replayed_realized: dict[tuple[str, str], Decimal] = {}

        for entry in self._entries:
            if entry.entry_id in seen_entry_ids:
                issues.append(f"DUPLICATE_LEDGER_ENTRY: '{entry.entry_id}'.")
            seen_entry_ids.add(entry.entry_id)

            if entry.entry_id.startswith(entry_prefix):
                suffix = entry.entry_id[len(entry_prefix) :]
                if suffix.isdigit():
                    seq_num = int(suffix)
                    if seq_num > self._entry_seq:
                        issues.append(
                            f"INVALID_ENTRY_SEQUENCE: entry '{entry.entry_id}' exceeds "
                            f"entry_seq ({self._entry_seq})."
                        )

            if entry.entry_type in ("trade_debit", "trade_credit", "fee", "realized_pnl_adjustment"):
                if entry.fill_id is not None:
                    ledger_fill_ids.add(entry.fill_id)

            if entry.entry_type == "trade_debit" and entry.fill_id is not None:
                if entry.fill_id in seen_fill_debits:
                    issues.append(f"DUPLICATE_FILL_SETTLEMENT: '{entry.fill_id}'.")
                seen_fill_debits.add(entry.fill_id)

            key = (entry.exchange_id, entry.currency)
            replayed_total.setdefault(key, Decimal("0"))
            replayed_available.setdefault(key, Decimal("0"))
            replayed_reserved.setdefault(key, Decimal("0"))

            if entry.entry_type in ("initial_balance", "trade_credit", "trade_debit", "fee"):
                replayed_total[key] += entry.amount
                replayed_available[key] += entry.amount
            elif entry.entry_type == "reserve":
                replayed_available[key] -= entry.amount
                replayed_reserved[key] += entry.amount
            elif entry.entry_type == "release_reservation":
                replayed_available[key] += entry.amount
                replayed_reserved[key] -= entry.amount
            elif entry.entry_type == "realized_pnl_adjustment":
                replayed_realized[key] = replayed_realized.get(key, Decimal("0")) + entry.amount

        # Validate settled_fill_ids covers every fill referenced in ledger entries
        missing_settled = ledger_fill_ids - self._settled_fill_ids
        if missing_settled:
            issues.append(
                f"SETTLED_FILL_MISMATCH: ledger references unsettled fill_ids {sorted(missing_settled)}."
            )

        # Validate active reservations aggregate to exact balance.reserved amounts
        active_reserved_by_key: dict[tuple[str, str], Decimal] = {}
        for order_id, (r_ex, r_ccy, r_amt) in self._reservations.items():
            if not isinstance(r_amt, Decimal) or not r_amt.is_finite() or r_amt <= Decimal("0"):
                issues.append(
                    f"INVALID_RESERVATION: order '{order_id}' has invalid reservation amount {r_amt!r}."
                )
                continue
            r_key = (r_ex.strip().lower(), r_ccy.strip().upper())
            active_reserved_by_key[r_key] = active_reserved_by_key.get(r_key, Decimal("0")) + r_amt

        all_keys = (
            set(self._balances.keys())
            | set(replayed_total.keys())
            | set(active_reserved_by_key.keys())
        )
        for key in sorted(all_keys):
            ex, ccy = key
            bal = self._balances.get(key)
            if bal is None:
                issues.append(f"MISSING_BALANCE_RECORD: ledger has {ex}:{ccy} but balance is absent.")
                continue
            if bal.total < Decimal("0") or bal.available < Decimal("0") or bal.reserved < Decimal("0"):
                issues.append(f"NEGATIVE_BALANCE: {ex}:{ccy} has negative component.")
            if bal.reserved > bal.total:
                issues.append(f"INVALID_RESERVATION: {ex}:{ccy} reserved ({bal.reserved}) > total ({bal.total}).")
            if bal.total != bal.available + bal.reserved:
                issues.append(
                    f"BALANCE_EQUATION_MISMATCH: {ex}:{ccy} total ({bal.total}) != "
                    f"available ({bal.available}) + reserved ({bal.reserved})."
                )

            expected_active_res = active_reserved_by_key.get(key, Decimal("0"))
            if bal.reserved != expected_active_res:
                issues.append(
                    f"RESERVATION_MISMATCH: {ex}:{ccy} balance.reserved ({bal.reserved}) != "
                    f"active reservations sum ({expected_active_res})."
                )

            rt = replayed_total.get(key, Decimal("0"))
            ra = replayed_available.get(key, Decimal("0"))
            rr = replayed_reserved.get(key, Decimal("0"))
            if bal.total != rt or bal.available != ra or bal.reserved != rr:
                issues.append(
                    f"LEDGER_BALANCE_MISMATCH: {ex}:{ccy} current=({bal.total}, {bal.available}, {bal.reserved}) "
                    f"!= replayed=({rt}, {ra}, {rr})."
                )

        # Validate positions, cost basis, average entry price, and realized P&L
        pos_realized_by_key: dict[tuple[str, str], Decimal] = {}
        for (ex, sym), pos in sorted(self._positions.items()):
            if pos.quantity < Decimal("0") or pos.cost_basis < Decimal("0") or pos.average_entry_price < Decimal("0"):
                issues.append(f"INVALID_POSITION: {ex}:{sym} has negative quantity, cost_basis, or average_entry_price.")
                continue
            if pos.quantity == Decimal("0"):
                if pos.cost_basis != Decimal("0") or pos.average_entry_price != Decimal("0"):
                    issues.append(
                        f"POSITION_COST_BASIS_MISMATCH: closed position {ex}:{sym} has non-zero "
                        f"cost_basis ({pos.cost_basis}) or average_entry_price ({pos.average_entry_price})."
                    )
            else:
                if pos.cost_basis <= Decimal("0"):
                    issues.append(
                        f"POSITION_COST_BASIS_MISMATCH: open position {ex}:{sym} has non-positive "
                        f"cost_basis ({pos.cost_basis}) for quantity ({pos.quantity})."
                    )
                else:
                    expected_avg = pos.cost_basis / pos.quantity
                    if pos.average_entry_price != expected_avg:
                        issues.append(
                            f"POSITION_AVG_PRICE_MISMATCH: {ex}:{sym} average_entry_price "
                            f"({pos.average_entry_price}) != cost_basis / quantity ({expected_avg})."
                        )
            rkey = (pos.exchange_id, pos.quote_currency)
            pos_realized_by_key[rkey] = pos_realized_by_key.get(rkey, Decimal("0")) + pos.realized_pnl

        all_realized_keys = set(pos_realized_by_key.keys()) | set(replayed_realized.keys())
        for rkey in sorted(all_realized_keys):
            p_pnl = pos_realized_by_key.get(rkey, Decimal("0"))
            l_pnl = replayed_realized.get(rkey, Decimal("0"))
            if p_pnl != l_pnl:
                issues.append(
                    f"REALIZED_PNL_MISMATCH: {rkey[0]}:{rkey[1]} position realized_pnl ({p_pnl}) "
                    f"!= ledger realized_pnl_adjustment sum ({l_pnl})."
                )

        return PortfolioReconciliationReport(
            is_reconciled=not issues,
            issues=tuple(issues),
            checked_at=ts,
        )

    def summarize(
        self,
        *,
        valuation_books: Sequence[OrderBookSnapshot] | None = None,
        max_age_seconds: int = 15,
        now: datetime | None = None,
    ) -> PortfolioSummary:
        """Return a deeply immutable reporting summary without combining incomparable currencies."""
        ts = _normalize_utc_timestamp(now) if now is not None else self._updated_at
        report = self.reconcile(checked_at=ts)

        fees_by_ccy: dict[str, Decimal] = {}
        for entry in self._entries:
            if entry.entry_type == "fee":
                fees_by_ccy[entry.currency] = fees_by_ccy.get(entry.currency, Decimal("0")) + (-entry.amount)

        realized_by_ccy: dict[str, Decimal] = {}
        pos_qty: dict[str, Decimal] = {}
        for (ex, sym), pos in self._positions.items():
            realized_by_ccy[pos.quote_currency] = (
                realized_by_ccy.get(pos.quote_currency, Decimal("0")) + pos.realized_pnl
            )
            pos_qty[f"{ex}:{sym}"] = pos.quantity

        unrealized_map: MappingProxyType[str, Decimal] | None = None
        if valuation_books is not None:
            unrealized_map = MappingProxyType(
                self.calculate_unrealized_pnl(
                    valuation_books, max_age_seconds=max_age_seconds, now=ts
                )
            )

        return PortfolioSummary(
            portfolio_id=self._portfolio_id,
            initial_balances=MappingProxyType(
                {f"{ex}:{ccy}": amt for (ex, ccy), amt in self._initial_balances.items()}
            ),
            current_balances=MappingProxyType(
                {f"{ex}:{ccy}": bal.total for (ex, ccy), bal in self._balances.items()}
            ),
            available_balances=MappingProxyType(
                {f"{ex}:{ccy}": bal.available for (ex, ccy), bal in self._balances.items()}
            ),
            reserved_balances=MappingProxyType(
                {f"{ex}:{ccy}": bal.reserved for (ex, ccy), bal in self._balances.items()}
            ),
            total_fees_by_currency=MappingProxyType(fees_by_ccy),
            realized_pnl_by_currency=MappingProxyType(realized_by_ccy),
            unrealized_pnl_by_currency=unrealized_map,
            position_quantities=MappingProxyType(pos_qty),
            reconciliation_status="reconciled" if report.is_reconciled else "failed",
        )

    def export_internal_state(self) -> dict[str, object]:
        """Export an isolated deep copy of internal ledger state for persistence staging."""
        return {
            "portfolio_id": self._portfolio_id,
            "created_at": self._created_at,
            "updated_at": self._updated_at,
            "balances": dict(self._balances),
            "initial_balances": dict(self._initial_balances),
            "positions": dict(self._positions),
            "reservations": dict(self._reservations),
            "entries": list(self._entries),
            "entry_ids": set(self._entry_ids),
            "settled_fill_ids": set(self._settled_fill_ids),
            "entry_seq": self._entry_seq,
        }

    def clone(self) -> "PortfolioLedger":
        """Create an isolated working copy of this PortfolioLedger."""
        return PortfolioLedger.from_persisted_state(
            **self.export_internal_state(),  # type: ignore[arg-type]
            require_reconciliation=False,
        )

    def apply_internal_state(self, state: Mapping[str, object]) -> None:
        """Controlled, non-failing publication of a validated & DB-committed candidate state."""
        self._portfolio_id = state["portfolio_id"]  # type: ignore[assignment]
        self._created_at = state["created_at"]  # type: ignore[assignment]
        self._updated_at = state["updated_at"]  # type: ignore[assignment]
        self._balances = dict(state["balances"])  # type: ignore[arg-type]
        self._initial_balances = dict(state["initial_balances"])  # type: ignore[arg-type]
        self._positions = dict(state["positions"])  # type: ignore[arg-type]
        self._reservations = dict(state["reservations"])  # type: ignore[arg-type]
        self._entries = list(state["entries"])  # type: ignore[arg-type]
        self._entry_ids = set(state["entry_ids"])  # type: ignore[arg-type]
        self._settled_fill_ids = set(state["settled_fill_ids"])  # type: ignore[arg-type]
        self._entry_seq = int(state["entry_seq"])  # type: ignore[arg-type]

    @classmethod
    def from_persisted_state(
        cls,
        *,
        portfolio_id: str,
        created_at: datetime,
        updated_at: datetime,
        balances: Mapping[tuple[str, str], PortfolioBalance],
        initial_balances: Mapping[tuple[str, str], Decimal],
        positions: Mapping[tuple[str, str], Position],
        reservations: Mapping[str, tuple[str, str, Decimal]],
        entries: Sequence[PortfolioLedgerEntry],
        entry_ids: set[str] | None = None,
        settled_fill_ids: set[str] | None = None,
        entry_seq: int = 0,
        require_reconciliation: bool = True,
    ) -> "PortfolioLedger":
        """Reconstruct a PortfolioLedger from persisted records and optionally reconcile."""
        obj = cls.__new__(cls)
        obj._portfolio_id = portfolio_id.strip()
        obj._created_at = _normalize_utc_timestamp(created_at)
        obj._updated_at = _normalize_utc_timestamp(updated_at)
        obj._balances = dict(balances)
        obj._initial_balances = dict(initial_balances)
        obj._positions = dict(positions)
        obj._reservations = dict(reservations)
        obj._entries = list(entries)
        obj._entry_ids = set(entry_ids) if entry_ids is not None else {e.entry_id for e in entries}
        obj._settled_fill_ids = set(settled_fill_ids) if settled_fill_ids is not None else set()
        obj._entry_seq = int(entry_seq)

        if require_reconciliation:
            report = obj.reconcile(checked_at=obj._updated_at)
            if not report.is_reconciled:
                raise ExecutionValidationError(
                    f"RECOVERY_RECONCILIATION_FAILED: {'; '.join(report.issues)}"
                )
        return obj

