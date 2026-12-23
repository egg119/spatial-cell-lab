"""Structured results for cell- and grid-centered neighborhood analyses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(slots=True)
class NeighborhoodResult:
    """Neighborhood composition table with stable population-column metadata."""

    table: pd.DataFrame
    parameters: dict[str, Any]
    population_columns: dict[str, dict[str, str]]
    warnings: list[str] = field(default_factory=list)
