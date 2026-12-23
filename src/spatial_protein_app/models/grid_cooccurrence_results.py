"""Independent 5.3 grid cooccurrence contract; never reuses Pearson artifact semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.regions import RegionAnnotation


@dataclass(frozen=True, slots=True)
class GridCooccurrenceConfig:
    sample_id: str | None = None
    cell_type_column: str = "CellType"
    selected_types: tuple[str, ...] | None = None
    grid_shape: Literal["square", "hex"] = "square"
    side_length: float = 226.0  # Editable example in actual coordinate units, not a universal physical scale.
    point_size: float = 5.0  # Display area in pt² only.
    observation_roi: RegionAnnotation | None = None
    roi_sample_id: str | None = None
    max_cells: int = 1_000_000
    max_types: int = 64
    max_grids: int = 20_000
    max_candidates: int = 100_000
    max_vertices: int = 300_000
    max_count_entries: int = 1_000_000
    max_display_cells: int = 20_000


@dataclass(frozen=True, slots=True)
class GridCooccurrenceResult:
    config: GridCooccurrenceConfig
    types: tuple[str, ...]
    window: BaseGeometry
    geometries: tuple[BaseGeometry, ...]
    grids: pd.DataFrame
    cells: pd.DataFrame
    pairs: pd.DataFrame
    z_matrix: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
