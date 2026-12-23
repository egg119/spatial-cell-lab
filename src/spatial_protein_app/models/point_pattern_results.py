"""Structured results for Ripley-based spatial point-pattern analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from shapely.geometry.base import BaseGeometry


@dataclass(slots=True)
class PointPatternResult:
    """Ripley statistics, selected population cells, summary, and provenance."""

    statistics: pd.DataFrame
    population_cells: pd.DataFrame
    summary: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    # Append-only: legacy tables/constructors keep their original meaning.
    window_statistics: pd.DataFrame = field(default_factory=pd.DataFrame)
    window_cells: pd.DataFrame = field(default_factory=pd.DataFrame)
    window_geometry: BaseGeometry | None = None
