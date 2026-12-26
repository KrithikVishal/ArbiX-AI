"""Exact Decimal formatting helpers for dashboard display (Milestone 8.1).

Never converts financial values to binary float and never combines different currencies.
"""

from __future__ import annotations

from decimal import Decimal


def format_decimal(value: Decimal) -> str:
    """Format a finite ``Decimal`` exactly without float conversion or scientific notation."""
    if not isinstance(value, Decimal):
        raise TypeError(f"Expected Decimal, got {type(value).__name__}.")
    if not value.is_finite():
        raise ValueError(f"Cannot format non-finite Decimal: {value!r}.")
    if value == Decimal("0"):
        return "0"

    text = format(value, "f")
    if "." in text:
        int_part, frac_part = text.split(".", 1)
        frac_part = frac_part.rstrip("0")
        text = f"{int_part}.{frac_part}" if frac_part else int_part

    sign = "-" if text.startswith("-") else ""
    unsigned = text[1:] if sign else text
    if "." in unsigned:
        int_part, frac_part = unsigned.split(".", 1)
        grouped_int = f"{int(int_part):,}"
        return f"{sign}{grouped_int}.{frac_part}"
    return f"{sign}{int(unsigned):,}"


def format_amount(value: Decimal, currency: str) -> str:
    """Format a finite ``Decimal`` with its explicit uppercase currency label."""
    if not isinstance(currency, str):
        raise TypeError(f"Expected currency str, got {type(currency).__name__}.")
    ccy = currency.strip().upper()
    if not ccy:
        raise ValueError("Currency label cannot be empty.")
    return f"{format_decimal(value)} {ccy}"
