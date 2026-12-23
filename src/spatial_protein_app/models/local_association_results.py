"""Approved M5B B contract, independent of K/L, Pearson and grid Z."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.regions import RegionAnnotation


@dataclass(frozen=True, slots=True)
class LocalAssociationConfig:
    sample_id: str | None = None
    cell_type_column: str = "CellType"
    type_a: str = "A"
    type_b: str = "B"
    radius: float = 15.0
    sigma: float = 15.0
    kernel_radius: float = 100.0
    grid_step: float = 1.0
    point_size: float = 5.0
    epsilon: float = .5
    min_pairs: int = 3
    min_expected: float = 1.0
    observation_roi: RegionAnnotation | None = None
    roi_sample_id: str | None = None
    max_cells: int = 100_000
    max_grid: int = 250_000
    max_pairs: int = 1_000_000
    max_kernel: int = 1_000_000
    max_memory_mib: float = 512.0
    max_vertices: int = 300_000
    max_components: int = 128
    max_display_cells: int = 20_000
    enhance_contrast: bool = False  # Display only; never changes scientific scores/support.


@dataclass(frozen=True, slots=True)
class LocalAssociationResult:
    config: LocalAssociationConfig
    window: BaseGeometry
    cells: pd.DataFrame
    pairs: pd.DataFrame
    grid: pd.DataFrame
    components: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
