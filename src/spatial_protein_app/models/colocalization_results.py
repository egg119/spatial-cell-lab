"""Structured results for directional cell-colocalization analyses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class PearsonCorrelationResult:
    """One Pearson neighborhood correlation with its validity explanation."""

    coefficient: float
    p_value: float
    n_neighborhoods: int
    explanation: str | None = None


@dataclass(slots=True)
class NeighborhoodCorrelationMatrixResult:
    """Pairwise neighborhood correlations, p-values, sample sizes, and notes."""

    correlations: pd.DataFrame
    p_values: pd.DataFrame
    n_neighborhoods: pd.DataFrame
    explanations: pd.DataFrame
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ColocalizationResult:
    """Directional distances/counts plus grid-neighborhood correlation output."""

    overview: pd.DataFrame
    nearest_a_to_b: pd.DataFrame
    nearest_b_to_a: pd.DataFrame
    neighbors_a_to_b: pd.DataFrame
    neighbors_b_to_a: pd.DataFrame
    grid_neighborhoods: pd.DataFrame
    correlation: PearsonCorrelationResult
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
