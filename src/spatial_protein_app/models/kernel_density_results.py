"""Independent M6B point-intensity KDE contract; no radius-count reinterpretation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.regions import RegionAnnotation


@dataclass(frozen=True, slots=True)
class KernelDensityConfig:
    sample_id: str | None = None
    cell_type_column: str = "CellType"
    selected_types: tuple[str, ...] = ()
    grid_step: float = 15.0
    observation_roi: RegionAnnotation | None = None
    roi_sample_id: str | None = None
    max_cells: int = 1_000_000
    max_types: int = 12
    max_grid_points: int = 200_000
    max_output_rows: int = 1_500_000
    max_kernel_evaluations: int = 2_000_000_000
    max_boundary_evaluations: int = 1_000_000_000
    max_boundary_nodes: int = 100_000
    integration_tolerance: float = 1e-8


@dataclass(frozen=True, slots=True)
class KernelDensityResult:
    config: KernelDensityConfig
    window: BaseGeometry
    cells: pd.DataFrame
    types: tuple[str, ...]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    table: pd.DataFrame
    statistics: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
