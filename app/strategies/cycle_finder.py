"""Automatic single-exchange triangular arbitrage cycle discovery.

Pure graph-based discovery independent of CCXT and hardcoded asset lists.
Finds all valid 3-leg directed cycles starting and ending at ``start_asset``
with no repeated trading pairs and no repeated intermediate assets.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, field_validator

ConversionDirection = Literal["sell_base", "buy_base"]


class TriangularLeg(BaseModel):
    """Single directed conversion step inside a triangular cycle."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    symbol: str
    base_asset: str
    quote_asset: str
    input_asset: str
    output_asset: str
    direction: ConversionDirection

    @field_validator("symbol", "base_asset", "quote_asset", "input_asset", "output_asset")
    @classmethod
    def uppercase_identifiers(cls, value: str) -> str:
        return value.upper()


class TriangularCycle(BaseModel):
    """A valid 3-market triangular conversion cycle on a single exchange."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    exchange: str
    start_asset: str
    legs: tuple[TriangularLeg, TriangularLeg, TriangularLeg]

    @field_validator("exchange")
    @classmethod
    def lowercase_exchange(cls, value: str) -> str:
        return value.lower()

    @field_validator("start_asset")
    @classmethod
    def uppercase_start_asset(cls, value: str) -> str:
        return value.upper()

    @property
    def symbols(self) -> tuple[str, str, str]:
        return (self.legs[0].symbol, self.legs[1].symbol, self.legs[2].symbol)

    @property
    def path(self) -> str:
        return (
            f"{self.start_asset} -> {self.legs[0].output_asset} "
            f"-> {self.legs[1].output_asset} -> {self.legs[2].output_asset}"
        )


def _split_symbol(symbol: str) -> tuple[str, str] | None:
    """Parse ``BASE/QUOTE`` into uppercase ``(base, quote)`` or return None."""
    cleaned = symbol.strip().upper()
    if "/" not in cleaned:
        return None
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1] or parts[0] == parts[1]:
        return None
    return parts[0], parts[1]


def find_triangular_cycles(
    exchange: str,
    symbols: Sequence[str],
    *,
    start_asset: str = "USDT",
) -> list[TriangularCycle]:
    """Discover unique valid 3-leg cycles on a single exchange.

    Args:
        exchange: Lowercase or mixed-case exchange identifier.
        symbols: Available trading pair symbols in ``BASE/QUOTE`` format.
        start_asset: Asset to begin and end each cycle with (default: ``USDT``).

    Returns:
        Deterministically sorted list of unique ``TriangularCycle`` instances.
    """
    exchange_id = exchange.strip().lower()
    if not exchange_id:
        raise ValueError("exchange cannot be empty.")

    start = start_asset.strip().upper()
    if not start:
        raise ValueError("start_asset cannot be empty.")

    # Build directed adjacency graph: input_asset -> list[TriangularLeg]
    adjacency: dict[str, list[TriangularLeg]] = defaultdict(list)
    seen_symbols: set[str] = set()

    for raw_symbol in symbols:
        parsed = _split_symbol(raw_symbol)
        if parsed is None:
            continue
        base, quote = parsed
        normalized_symbol = f"{base}/{quote}"
        if normalized_symbol in seen_symbols:
            continue
        seen_symbols.add(normalized_symbol)

        # Selling BASE for QUOTE executes on the bid side.
        adjacency[base].append(
            TriangularLeg(
                symbol=normalized_symbol,
                base_asset=base,
                quote_asset=quote,
                input_asset=base,
                output_asset=quote,
                direction="sell_base",
            )
        )
        # Buying BASE using QUOTE executes on the ask side.
        adjacency[quote].append(
            TriangularLeg(
                symbol=normalized_symbol,
                base_asset=base,
                quote_asset=quote,
                input_asset=quote,
                output_asset=base,
                direction="buy_base",
            )
        )

    cycles: list[TriangularCycle] = []
    seen_cycle_keys: set[tuple[str, ...]] = set()

    for leg1 in adjacency.get(start, ()):
        asset1 = leg1.output_asset
        if asset1 == start:
            continue
        for leg2 in adjacency.get(asset1, ()):
            if leg2.symbol == leg1.symbol:
                continue
            asset2 = leg2.output_asset
            if asset2 in (start, asset1):
                continue
            for leg3 in adjacency.get(asset2, ()):
                if leg3.symbol in (leg1.symbol, leg2.symbol):
                    continue
                if leg3.output_asset != start:
                    continue

                key = (
                    exchange_id,
                    leg1.symbol,
                    leg1.input_asset,
                    leg2.symbol,
                    leg2.input_asset,
                    leg3.symbol,
                    leg3.input_asset,
                )
                if key in seen_cycle_keys:
                    continue
                seen_cycle_keys.add(key)
                cycles.append(
                    TriangularCycle(
                        exchange=exchange_id,
                        start_asset=start,
                        legs=(leg1, leg2, leg3),
                    )
                )

    cycles.sort(key=lambda c: (c.exchange, c.symbols, c.path))
    return cycles
