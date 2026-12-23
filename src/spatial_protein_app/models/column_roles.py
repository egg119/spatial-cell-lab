"""Analysis roles assigned independently from pandas storage dtypes."""

from __future__ import annotations

from enum import StrEnum


class ColumnRole(StrEnum):
    """Semantic roles used by import, GUI selection, and later analyses."""

    CELL_ID = "cell_id"
    X = "x"
    Y = "y"
    Z = "z"
    EXPRESSION = "expression"
    CLASSIFICATION = "classification"
    MORPHOLOGY = "morphology"
    SAMPLE_ID = "sample_id"
    ROI = "roi"
    OTHER = "other"
