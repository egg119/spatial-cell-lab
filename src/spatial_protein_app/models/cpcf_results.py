"""M6A approved 2D visible-annulus CPCF contract, independent of K/L."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.regions import RegionAnnotation


@dataclass(frozen=True, slots=True)
class CPCFConfig:
    sample_id: str | None = None
    cell_type_column: str = "CellType"
    selected_types: tuple[str, ...] = ()
    maximum_distance: float = 100.0  # Largest annulus CENTER, not a hard distance cutoff.
    search_step: float = 10.0
    width: float = 10.0
    observation_roi: RegionAnnotation | None = None
    roi_sample_id: str | None = None
    max_cells: int = 100_000
    max_panels: int = 64
    max_radii: int = 1000
    max_query_entries: int = 20_000_000
    max_clipped_annuli: int = 200_000
    max_geometry_vertices: int = 250_000_000
    max_window_vertices: int = 100_000
    max_memory_mib: float = 512.0  # Conservative workspace estimate, not an OS RSS guarantee.
    relative_area_error: float = .005
    initial_quad: int = 32
    maximum_quad: int = 1024


@dataclass(frozen=True, slots=True)
class CPCFResult:
    config: CPCFConfig
    window: BaseGeometry
    cells: pd.DataFrame
    pairs: pd.DataFrame
    curves: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
