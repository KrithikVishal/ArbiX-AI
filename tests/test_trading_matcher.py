"""Deterministic offline tests for Milestone 6.1 OrderBookMatcher & LiquidityLedger."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.data.validator import MarketDataValidator
from app.risk.fees import FeeSchedule
from app.trading.config import PaperTradingConfig
from app.trading.exceptions import ExecutionValidationError
from app.trading.fees import ExecutionFeeCalculator
from app.trading.matcher import LiquidityLedger, OrderBookMatcher
from app.trading.models import PaperOrder


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _book(
    *,
    exchange: str = "binance",
    symbol: str = "BTC/USDT",
    bids: list[tuple[str, str]] | None = None,
    asks: list[tuple[str, str]] | None = None,
    timestamp: datetime | None = None,
) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        exchange=exchange,
        symbol=symbol,
        bids=tuple(
            OrderBookLevel(price=Decimal(p), quantity=Decimal(q))
            for p, q in (bids if bids is not None else [("89900", "0.5"), ("89800", "0.5")])
        ),
        asks=tuple(
            OrderBookLevel(price=Decimal(p), quantity=Decimal(q))
            for p, q in (asks if asks is not None else [("90000", "0.5"), ("90100", "0.5")])
        ),
        timestamp=timestamp or _now(),
    )


def _order(
    *,
    order_id: str = "ord-1",
    exchange_id: str = "binance",
    symbol: str = "BTC/USDT",
    side: str = "buy",
    qty: str = "0.8",
    created_at: datetime | None = None,
) -> PaperOrder:
    ts = created_at or _now()
    return PaperOrder(
        order_id=order_id,
        opportunity_id="opp-1",
        exchange_id=exchange_id,
        symbol=symbol,
        side=side,  # type: ignore[arg-type]
        order_type="market",
        requested_quantity=Decimal(qty),
        status="pending",
        created_at=ts,
        updated_at=ts,
    )


def _cfg(**overrides: object) -> PaperTradingConfig:
    data: dict[str, object] = {
        "enabled": True,
        "starting_balance": Decimal("100000"),
        "base_currency": "USDT",
        "fee_mode": "fixed_rate",
        "fixed_fee_rate": Decimal("0.001"),
        "slippage_mode": "order_book_only",
        "max_execution_slippage_percent": Decimal("5.0"),
        "allow_partial_fills": False,
        "max_order_book_age_seconds": 15,
    }
    data.update(overrides)
    return PaperTradingConfig(**data)  # type: ignore[arg-type]


def _matcher(cfg: PaperTradingConfig, **kwargs: object) -> OrderBookMatcher:
    fee_calc = ExecutionFeeCalculator(
        cfg.fee_mode,
        fee_schedule=kwargs.get("fee_schedule"),  # type: ignore[arg-type]
        fixed_fee_rate=cfg.fixed_fee_rate,
    )
    return OrderBookMatcher(cfg, fee_calc)


class TestOrderBookMatching:
    def test_buy_across_multiple_ask_levels_with_exact_vwap_and_fees(self) -> None:
        book = _book(asks=[("90000", "0.5"), ("90100", "0.5"), ("90500", "1.0")])
        before = book.model_dump()
        cfg = _cfg()
        ledger = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        result = _matcher(cfg).match_order(_order(side="buy", qty="0.8"), ledger, executed_at=_now())

        assert result.order.status == "filled"
        assert result.filled_quantity == Decimal("0.8")
        assert result.remaining_quantity == Decimal("0")
        assert len(result.fills) == 2
        assert result.fills[0].fill_price == Decimal("90000")
        assert result.fills[0].filled_quantity == Decimal("0.5")
        assert result.fills[0].fee_amount == Decimal("0.0005")
        assert result.fills[0].fee_currency == "BTC"
        assert result.fills[1].fill_price == Decimal("90100")
        assert result.fills[1].filled_quantity == Decimal("0.3")
        assert result.fills[1].fee_amount == Decimal("0.0003")
        assert result.fills[1].fee_currency == "BTC"

        expected_vwap = (Decimal("0.5") * Decimal("90000") + Decimal("0.3") * Decimal("90100")) / Decimal("0.8")
        assert result.volume_weighted_avg_price == expected_vwap
        assert result.reference_price == Decimal("90000")
        # Original snapshot is never mutated
        assert book.model_dump() == before

    def test_sell_across_multiple_bid_levels_with_exact_vwap_and_fees(self) -> None:
        book = _book(bids=[("89900", "0.4"), ("89800", "0.6")])
        cfg = _cfg()
        ledger = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        result = _matcher(cfg).match_order(_order(side="sell", qty="0.7"), ledger, executed_at=_now())

        assert result.order.status == "filled"
        assert result.filled_quantity == Decimal("0.7")
        assert len(result.fills) == 2
        assert result.fills[0].fill_price == Decimal("89900")
        assert result.fills[0].fee_currency == "USDT"
        assert result.fills[0].fee_amount == Decimal("0.4") * Decimal("89900") * Decimal("0.001")
        assert result.fills[1].fill_price == Decimal("89800")
        assert result.fills[1].filled_quantity == Decimal("0.3")
        assert result.fills[1].fee_currency == "USDT"
        assert result.fills[1].fee_amount == Decimal("0.3") * Decimal("89800") * Decimal("0.001")
        expected_vwap = (Decimal("0.4") * Decimal("89900") + Decimal("0.3") * Decimal("89800")) / Decimal("0.7")
        assert result.volume_weighted_avg_price == expected_vwap

    def test_multiple_orders_share_ledger_and_separate_ledgers_are_isolated(self) -> None:
        book = _book(asks=[("90000", "0.6"), ("90100", "0.4")])
        cfg = _cfg()
        matcher = _matcher(cfg)

        ledger1 = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        r1 = matcher.match_order(_order(order_id="o1", qty="0.5"), ledger1, executed_at=_now())
        r2 = matcher.match_order(_order(order_id="o2", qty="0.5"), ledger1, executed_at=_now())
        r3 = matcher.match_order(_order(order_id="o3", qty="0.1"), ledger1, executed_at=_now())

        assert r1.order.status == "filled"
        assert r1.fills[0].fill_price == Decimal("90000")
        assert r2.order.status == "filled"
        assert r2.fills[0].fill_price == Decimal("90000")
        assert r2.fills[0].filled_quantity == Decimal("0.1")
        assert r2.fills[1].fill_price == Decimal("90100")
        assert r2.fills[1].filled_quantity == Decimal("0.4")
        assert r3.order.status == "rejected"
        assert "INSUFFICIENT_LIQUIDITY" in (r3.failure_reason or "")

        # Independent ledger starts fresh
        ledger2 = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        r_fresh = matcher.match_order(_order(order_id="o1", qty="0.5"), ledger2, executed_at=_now())
        assert r_fresh == r1

    def test_partial_fill_policy_enabled_vs_disabled(self) -> None:
        book = _book(asks=[("90000", "0.3")])

        # Disabled: rejects without consuming liquidity
        cfg_no_partial = _cfg(allow_partial_fills=False)
        ledger_no = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        rej = _matcher(cfg_no_partial).match_order(_order(qty="0.5"), ledger_no, executed_at=_now())
        assert rej.order.status == "rejected"
        assert rej.fills == ()
        assert ledger_no.get_side_snapshot("binance", "BTC/USDT", "buy")[0][1] == Decimal("0.3")

        # Enabled: partially fills available 0.3
        cfg_partial = _cfg(allow_partial_fills=True)
        ledger_yes = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        part = _matcher(cfg_partial).match_order(_order(qty="0.5"), ledger_yes, executed_at=_now())
        assert part.order.status == "partially_filled"
        assert part.filled_quantity == Decimal("0.3")
        assert part.remaining_quantity == Decimal("0.2")
        assert ledger_yes.get_side_snapshot("binance", "BTC/USDT", "buy")[0][1] == Decimal("0")

    def test_adverse_slippage_never_improves_price_and_enforces_limit(self) -> None:
        book = _book(
            bids=[("90000", "1.0")],
            asks=[("90100", "1.0")],
        )
        cfg = _cfg(
            slippage_mode="fixed_adverse_slippage",
            fixed_adverse_slippage_percent=Decimal("0.20"),
            max_execution_slippage_percent=Decimal("0.50"),
        )
        ledger = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        buy_res = _matcher(cfg).match_order(_order(order_id="b1", side="buy", qty="0.5"), ledger, executed_at=_now())
        sell_res = _matcher(cfg).match_order(_order(order_id="s1", side="sell", qty="0.5"), ledger, executed_at=_now())

        assert buy_res.order.status == "filled"
        assert buy_res.fills[0].fill_price == Decimal("90100") * Decimal("1.002")
        assert buy_res.fills[0].fill_price > Decimal("90100")
        assert buy_res.slippage_percent == Decimal("0.20")

        assert sell_res.order.status == "filled"
        assert sell_res.fills[0].fill_price == Decimal("90000") * Decimal("0.998")
        assert sell_res.fills[0].fill_price < Decimal("90000")
        assert sell_res.slippage_percent == Decimal("0.20")

        # Slippage exceeding max rejects without consuming liquidity
        cfg_tight = _cfg(
            slippage_mode="fixed_adverse_slippage",
            fixed_adverse_slippage_percent=Decimal("0.60"),
            max_execution_slippage_percent=Decimal("0.50"),
        )
        ledger2 = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        rej = _matcher(cfg_tight).match_order(_order(side="buy", qty="0.5"), ledger2, executed_at=_now())
        assert rej.order.status == "rejected"
        assert "SLIPPAGE_LIMIT_EXCEEDED" in (rej.failure_reason or "")
        assert ledger2.get_side_snapshot("binance", "BTC/USDT", "buy")[0][1] == Decimal("1.0")

    def test_100_percent_sell_slippage_rejects_non_positive_price(self) -> None:
        book = _book(bids=[("90000", "1.0")], asks=[("90100", "1.0")])
        cfg = _cfg(
            slippage_mode="fixed_adverse_slippage",
            fixed_adverse_slippage_percent=Decimal("100"),
            max_execution_slippage_percent=Decimal("100"),
        )
        ledger = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        rej = _matcher(cfg).match_order(_order(side="sell", qty="0.5"), ledger, executed_at=_now())
        assert rej.order.status == "rejected"
        assert "INVALID_SLIPPAGE_PRICE" in (rej.failure_reason or "")

    def test_missing_exchange_fee_rejects_without_consuming_liquidity(self) -> None:
        book = _book(asks=[("90000", "1.0")])
        cfg = _cfg(fee_mode="exchange_configured", fixed_fee_rate=None)
        schedule = FeeSchedule(exchange_taker_fees={"kraken": Decimal("0.002")})
        ledger = LiquidityLedger([book], validator=MarketDataValidator(15), now=_now())
        rej = _matcher(cfg, fee_schedule=schedule).match_order(_order(qty="0.5"), ledger, executed_at=_now())
        assert rej.order.status == "rejected"
        assert "MISSING_FEE_CONFIGURATION" in (rej.failure_reason or "")
        assert ledger.get_side_snapshot("binance", "BTC/USDT", "buy")[0][1] == Decimal("1.0")

    def test_ledger_rejects_stale_duplicate_and_mismatched_books(self) -> None:
        stale_book = _book(timestamp=_now() - timedelta(seconds=60))
        with pytest.raises(ExecutionValidationError, match="STALE_DATA"):
            LiquidityLedger([stale_book], validator=MarketDataValidator(15), now=_now())

        good = _book()
        with pytest.raises(ExecutionValidationError, match="DUPLICATE_ORDER_BOOK"):
            LiquidityLedger([good, good], validator=MarketDataValidator(15), now=_now())

        with pytest.raises(ExecutionValidationError, match="SYMBOL_OR_EXCHANGE_MISMATCH"):
            LiquidityLedger(
                {("kraken", "BTC/USDT"): good},
                validator=MarketDataValidator(15),
                now=_now(),
            )
