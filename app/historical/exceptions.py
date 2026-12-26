"""Explicit exception hierarchy for historical market data infrastructure (Milestone 10.1)."""

from __future__ import annotations


class HistoricalDataError(Exception):
    """Base error for historical dataset import, validation, and storage failures."""


class DatasetIntegrityError(HistoricalDataError):
    """Raised when checksums, schemas, duplicates, conflicts, or ordering fail validation."""


class DatasetLimitExceededError(HistoricalDataError):
    """Raised when event size, reorder buffer, or active-symbol limits are exceeded."""


class DatasetNotFoundError(HistoricalDataError):
    """Raised when a requested historical dataset or manifest does not exist."""
