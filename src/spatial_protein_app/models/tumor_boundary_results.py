"""Structured outputs for Tumor-Immune Boundary Analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(slots=True)
class TumorImmuneBoundaryResult:
    """Distance-band statistics, cell distances, summaries, and provenance."""

    statistics: pd.DataFrame
    cell_distances: pd.DataFrame
    ecm_distances: pd.DataFrame
    summary: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
