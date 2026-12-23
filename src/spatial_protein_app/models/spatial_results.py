"""Structured Phase 2 spatial-analysis results retained independently of the GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from shapely.geometry.base import BaseGeometry


@dataclass(slots=True)
class NearestNeighborResult:
    """Per-source-cell nearest-target distances plus summary and provenance."""

    table: pd.DataFrame
    summary: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    # Additive drawing snapshots; legacy nearest table/summary stay unchanged.
    pair_coordinates: pd.DataFrame = field(default_factory=pd.DataFrame)
    context_cells: pd.DataFrame = field(default_factory=pd.DataFrame)
    sample_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    tissue_outline: BaseGeometry | None = None


@dataclass(slots=True)
class LocalDensityResult:
    """Per-source-cell radius counts plus optional physical density values."""

    table: pd.DataFrame
    summary: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ValidationComparisonResult:
    """Row-level numerical comparison and a compact pass/fail summary."""

    table: pd.DataFrame
    summary: dict[str, Any]
    parameters: dict[str, Any]
