"""Independent protein neighborhood co-abundance outputs."""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(slots=True)
class MultiProteinSpatialScoreResult:
    """One derived score table shared by display and export, including invalid rows."""

    score_table: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ProteinNeighborhoodCoenrichmentResult:
    """Raw columns are retained in all tables; plots may use shortened labels."""

    neighborhood_abundance_table: pd.DataFrame
    correlation_matrix: pd.DataFrame
    pair_statistics_table: pd.DataFrame
    grid_centers: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    spatial_score: MultiProteinSpatialScoreResult | None = None
