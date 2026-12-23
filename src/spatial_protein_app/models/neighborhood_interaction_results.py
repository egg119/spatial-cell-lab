"""Independent M4 contracts; neither SOM Regions nor M2 graph semantics change."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from spatial_protein_app.models.cell_graph_results import CellGraphConfig, CellGraphResult, HopCompositionResult


@dataclass(frozen=True, slots=True)
class NeighborhoodInteractionConfig:
    graph: CellGraphConfig = field(default_factory=CellGraphConfig)
    hop: int = 3
    n_clusters: int = 5
    random_seed: int = 42
    n_init: int = 5
    max_iter: int = 100
    point_size: float = 5.
    max_display_nodes: int = 12_000
    max_voronoi_nodes: int = 8_000
    max_clusters: int = 32
    roi_provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CategoryAdjacencyResult:
    """Canonical i<=j pairs; symmetric matrices mirror off-diagonals only."""

    pairs: pd.DataFrame
    nodes: pd.DataFrame
    observed: pd.DataFrame
    expected: pd.DataFrame
    ratio: pd.DataFrame
    score: pd.DataFrame
    row_fraction: pd.DataFrame
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class NeighborhoodInteractionResult:
    graph: CellGraphResult
    hop: HopCompositionResult
    labels: pd.DataFrame
    features: pd.DataFrame
    composition: pd.DataFrame
    composition_zscore: pd.DataFrame
    cluster_summary: pd.DataFrame
    neighborhood_adjacency: CategoryAdjacencyResult
    celltype_adjacency: CategoryAdjacencyResult
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
