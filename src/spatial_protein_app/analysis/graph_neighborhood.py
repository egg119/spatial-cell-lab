"""Bounded streaming shortest-hop composition, adapted from our verified PoC."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from threading import Event
from typing import Any

import numpy as np

from spatial_protein_app.analysis.cell_graph import CancelCheck, Progress, check_cancel, graph_fingerprint, require_positive_integer
from spatial_protein_app.models.cell_graph_results import CellGraphResult, GraphSafetyLimit, HopCompositionResult, HopConfig


def compute_hop_features(
    graph: CellGraphResult, cell_types: Sequence[str] | None = None, *, config: HopConfig | None = None,
    hops: tuple[int, ...] | None = None, cancel_event: Event | None = None,
    cancel_check: CancelCheck | None = None, progress: Progress | None = None,
) -> HopCompositionResult:
    """Full exact shells and cumulative balls; no A²/A³ or saved all-center sets.

    cell_types optionally specifies the FULL column vocabulary/order (may include
    absent types with zero columns), not a filter on the graph or denominators.
    M3 can select center rows afterwards without recomputing graph topology.
    """
    check_cancel(cancel_event, cancel_check)
    settings = config or HopConfig()
    requested = settings.hops if hops is None else hops
    if not isinstance(requested, tuple) or not requested or any(type(h) is not int or h not in {1, 2, 3} for h in requested):
        raise ValueError("M2 supports a nonempty tuple of 1/2/3 hops only.")
    if tuple(sorted(set(requested))) != requested:
        raise ValueError("hops must be unique and increasing.")
    for name in ("max_types", "max_reached_per_center", "max_candidate_entries", "max_memberships", "max_feature_bytes"):
        require_positive_integer(getattr(settings, name), name)
    if graph.fingerprint != graph_fingerprint(graph.nodes, graph.edges, graph.adjacency, graph.parameters):
        raise ValueError("Graph snapshot changed after construction; rebuild instead of reusing a stale fingerprint.")
    node_snapshot = graph.nodes[["node_id", "row_key", "sample_id", "cell_id", "cell_type"]].copy(deep=True)
    n = len(node_snapshot)
    adjacency = graph.adjacency
    if adjacency.shape != (n, n) or adjacency.dtype != bool or adjacency.nnz != 2 * len(graph.edges):
        raise ValueError("Expected the complete undirected boolean CSR snapshot.")
    actual_types = set(node_snapshot.cell_type.astype(str))
    if isinstance(cell_types, str):
        raise ValueError("cell_types must be a full vocabulary sequence, not a string.")
    types = tuple(sorted(actual_types)) if cell_types is None else tuple(cell_types)
    if any(not isinstance(t, str) for t in types) or len(set(types)) != len(types) or not actual_types <= set(types):
        raise ValueError("CellType column order must be unique and include every graph CellType; denominators cannot be filtered.")
    if len(types) > settings.max_types:
        raise GraphSafetyLimit("CellType feature budget exceeded before allocation.")
    max_hop = max(requested)
    # Peak array budget conservatively includes all intermediate hop layers,
    # full count/proportion outputs, denominators, marks, and label codes.
    feature_bytes = n * max_hop * (len(types) * 32 + 16) + 16 * n
    if feature_bytes > settings.max_feature_bytes:
        raise GraphSafetyLimit("Hop feature byte budget exceeded before allocation.")
    type_codes = {t: i for i, t in enumerate(types)}
    codes = np.asarray([type_codes[t] for t in node_snapshot.cell_type], dtype=np.int64)
    exact = np.zeros((n, max_hop, len(types)), dtype=np.int64)
    marks = np.zeros(n, dtype=np.int64)
    pointer, indices = adjacency.indptr, adjacency.indices
    degrees = np.diff(pointer)
    memberships, maximum_reached, maximum_candidates = 0, 0, 0
    for center in range(n):
        if center % 128 == 0:
            check_cancel(cancel_event, cancel_check)
            if progress:
                progress(int(5 + 85 * center / max(1, n)), f"Counting shortest 1..{max_hop}-hop neighborhoods: {center}/{n}")
        stamp = center + 1
        marks[center] = stamp
        frontier = np.asarray([center], dtype=np.int64)
        reached = 0
        for hop in range(max_hop):
            check_cancel(cancel_event, cancel_check)
            if not len(frontier):
                break
            entries = int(degrees[frontier].sum())
            maximum_candidates = max(maximum_candidates, entries)
            if entries > settings.max_candidate_entries:
                raise GraphSafetyLimit("BFS candidate-entry budget exceeded; no partial features are valid.")
            candidates = np.concatenate([indices[pointer[v]:pointer[v + 1]] for v in frontier])
            frontier = np.unique(candidates[marks[candidates] != stamp])
            marks[frontier] = stamp
            reached += len(frontier)
            memberships += len(frontier)
            if reached > settings.max_reached_per_center or memberships > settings.max_memberships:
                raise GraphSafetyLimit("BFS reached/membership budget exceeded; no partial features are valid.")
            exact[center, hop] = np.bincount(codes[frontier], minlength=len(types))
        maximum_reached = max(maximum_reached, reached)
    check_cancel(cancel_event, cancel_check)
    take = np.array(requested) - 1
    cumulative = np.cumsum(exact, axis=1, dtype=np.int64)[:, take].copy()
    exact = exact[:, take].copy()
    exact_denominators, cumulative_denominators = exact.sum(axis=2), cumulative.sum(axis=2)
    exact_proportions = np.full(exact.shape, np.nan)
    cumulative_proportions = np.full(cumulative.shape, np.nan)
    np.divide(exact, exact_denominators[:, :, None], out=exact_proportions, where=exact_denominators[:, :, None] > 0)
    np.divide(cumulative, cumulative_denominators[:, :, None], out=cumulative_proportions,
              where=cumulative_denominators[:, :, None] > 0)
    parameters: dict[str, Any] = asdict(settings) | {
        "algorithm_version": "shortest-hop-composition-v1", "hops": list(requested), "types": list(types),
        "graph_fingerprint": graph.fingerprint, "source_fingerprint": graph.source_fingerprint,
        "hop_unit": "topological edge count, not physical distance", "center_excluded": True,
        "denominator": "all distinct nodes in the exact shell / cumulative ball; all graph CellTypes",
        "empty_proportion": "NaN (undefined), counts=0", "memberships": memberships,
        "maximum_reached": maximum_reached, "maximum_candidate_entries": maximum_candidates,
        "estimated_peak_feature_bytes": feature_bytes, "column_order": "hop-major, type-minor",
    }
    fingerprint = hashlib.sha256(json.dumps(parameters, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    warnings = list(graph.warnings)
    empty = int(np.count_nonzero(exact_denominators == 0))
    if empty:
        warnings.append(f"{empty} exact center/layer combinations have no neighbors; their proportions are undefined (NaN).")
    for array in (exact, cumulative, exact_denominators, cumulative_denominators, exact_proportions, cumulative_proportions):
        array.setflags(write=False)
    if progress:
        progress(100, "Shared shortest-hop composition complete")
    check_cancel(cancel_event, cancel_check)
    if graph.fingerprint != graph_fingerprint(graph.nodes, graph.edges, graph.adjacency, graph.parameters):
        raise ValueError("Graph snapshot changed during hop computation; no mixed/partial result is valid.")
    return HopCompositionResult(node_snapshot,
        types, requested, exact, cumulative, exact_denominators, cumulative_denominators, exact_proportions,
        cumulative_proportions, graph.fingerprint, fingerprint, parameters, warnings)
