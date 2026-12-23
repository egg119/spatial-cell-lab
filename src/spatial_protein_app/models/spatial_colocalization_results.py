"""Structured outputs for ECM cell-level neighborhood enrichment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(slots=True)
class SpatialColocalizationIndexResult:
    """Directional enrichment matrix, pair statistics, cells, and provenance."""

    enrichment_matrix: pd.DataFrame
    pair_statistics: pd.DataFrame
    per_cell_neighborhoods: pd.DataFrame
    summary: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
