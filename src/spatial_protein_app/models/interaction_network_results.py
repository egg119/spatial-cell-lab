"""Structured Region Interaction Network analysis results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(slots=True)
class InteractionNetworkResult:
    """Region assignments, adjacency matrices, summaries, and provenance."""

    region_assignments: pd.DataFrame
    cell_display_regions: pd.DataFrame
    region_summary: pd.DataFrame
    davies_bouldin: pd.DataFrame
    raw_adjacency: pd.DataFrame
    interaction_percentage: pd.DataFrame
    network_edges: pd.DataFrame
    summary: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
