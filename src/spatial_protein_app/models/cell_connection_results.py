"""5.3 presentation contract consuming, not redefining, the M2 shared graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from spatial_protein_app.models.cell_graph_results import CellGraphConfig, CellGraphResult, HopCompositionResult, HopConfig


@dataclass(frozen=True, slots=True)
class CellConnectionConfig:
    graph: CellGraphConfig = field(default_factory=CellGraphConfig)
    hop: HopConfig = field(default_factory=HopConfig)
    center_types: tuple[str, ...] | None = None
    roi_provenance: dict[str, Any] = field(default_factory=dict)
    point_size: float = 15.  # Base area pt²; dense maps reduce marker area, never statistics.
    display_hop: int = 3
    display_metric: Literal["count", "proportion"] = "count"
    display_center: str | None = None
    display_mode: Literal["both", "exact", "cumulative"] = "both"
    max_display_nodes: int = 12_000
    max_display_edges: int = 25_000
    display_seed: int = 42
    max_result_samples: int = 8
    max_summary_rows: int = 200_000


@dataclass(frozen=True, slots=True)
class CellConnectionResult:
    graph: CellGraphResult
    hop: HopCompositionResult
    degree_table: pd.DataFrame
    degree_summary: pd.DataFrame
    contact_summary: pd.DataFrame
    hop_summary: pd.DataFrame
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
