"""Structured cell-density results kept independent of plotting and the GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

DensityGridValue = Literal["local_count", "density"]


@dataclass(slots=True)
class DensityGrid:
    """One sample's raw XY grid counts and area-normalized densities."""

    sample_id: str
    count_values: np.ndarray
    density_values: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    table: pd.DataFrame
    bin_size: float
    density_unit: str


@dataclass(slots=True)
class DensityDisplayGrid:
    """Display-only grid that retains an untouched copy of its raw source values."""

    values: np.ndarray
    raw_values: np.ndarray
    value_mode: DensityGridValue
    gaussian_sigma: float
    parameters: dict[str, Any]


@dataclass(slots=True)
class CellDensityResult:
    """Cell-centered density values, grid maps, statistics, and provenance."""

    table: pd.DataFrame
    statistics: pd.DataFrame
    grids: dict[str, DensityGrid]
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
