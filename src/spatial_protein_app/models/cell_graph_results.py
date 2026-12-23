"""Standalone shared 2D graph/hop contracts; no UI or global cache state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from shapely.geometry.base import BaseGeometry


class GraphSafetyLimit(RuntimeError):
    """The entire computation was refused; no partial result is valid."""


class GraphCancelled(RuntimeError):
    """Cooperative cancellation; callers must not install a partial result."""


@dataclass(frozen=True, slots=True)
class CellGraphConfig:
    """Participation changes topology; later display/center selection does not.

    ROI keys are explicit Sample IDs in the dataset's current coordinate system.
    Budgets are engineering limits, never truncation or scientific sampling.
    """

    method: Literal["delaunay", "knn"] = "delaunay"
    k: int = 6
    dimensions: Literal["2d"] = "2d"
    min_length: float = 0.
    max_length: float | None = None
    cell_type_column: str = "CellType"
    sample_ids: tuple[str, ...] | None = None
    participating_types: tuple[str, ...] | None = None
    roi_by_sample: Mapping[str, BaseGeometry] | None = None
    duplicate_policy: Literal["reject", "isolate", "allow_knn"] = "isolate"
    max_nodes: int = 1_000_000
    max_edges: int = 4_000_000
    max_candidate_entries: int = 8_000_000


@dataclass(frozen=True, slots=True)
class CellGraphResult:
    """node_id indexes CSR; row_key is the original positional dataset identity.

    Edges are canonical (source < target), one physical edge per row. Source and
    target refer to node_id, never an ambiguous DataFrame index or CellID join.
    """

    nodes: pd.DataFrame
    edges: pd.DataFrame
    adjacency: csr_matrix
    source_fingerprint: str
    fingerprint: str
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class HopConfig:
    """Shortest topological hops only; no distance-radius or clustering policy."""

    hops: tuple[int, ...] = (1, 2, 3)
    max_types: int = 64
    max_reached_per_center: int = 20_000
    max_candidate_entries: int = 200_000
    max_memberships: int = 80_000_000
    max_feature_bytes: int = 256 * 2**20


@dataclass(frozen=True, slots=True)
class HopCompositionResult:
    """Arrays are (node, requested hop, CellType); denominators are (node, hop).

    All retained types contribute to denominators. Empty proportions are NaN,
    not 0%. Node identities and graph fingerprint allow M3/M4 to share inputs.
    """

    nodes: pd.DataFrame
    types: tuple[str, ...]
    hops: tuple[int, ...]
    exact_counts: np.ndarray
    cumulative_counts: np.ndarray
    exact_denominators: np.ndarray
    cumulative_denominators: np.ndarray
    exact_proportions: np.ndarray
    cumulative_proportions: np.ndarray
    graph_fingerprint: str
    fingerprint: str
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def matrix(self, kind: Literal["exact", "cumulative"] = "cumulative", *, proportions: bool = True) -> np.ndarray:
        """Copy in hop-major/type-minor column order; no silent NaN imputation."""
        if kind not in {"exact", "cumulative"}:
            raise ValueError("Feature kind must be exact or cumulative.")
        array = (self.exact_proportions if kind == "exact" else self.cumulative_proportions) if proportions else (
            self.exact_counts if kind == "exact" else self.cumulative_counts
        )
        return array.reshape(len(self.nodes), len(self.hops) * len(self.types)).copy()
