"""M4: selected-h cumulative composition KMeans and descriptive stub adjacency."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from spatial_protein_app.analysis.cell_graph import Progress, build_cell_graph, check_cancel, require_positive_integer
from spatial_protein_app.analysis.graph_neighborhood import compute_hop_features
from spatial_protein_app.models.cell_graph_results import CellGraphResult, HopConfig
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.neighborhood_interaction_results import (
    CategoryAdjacencyResult,
    NeighborhoodInteractionConfig,
    NeighborhoodInteractionResult,
)


def category_adjacency(graph: CellGraphResult, labels: np.ndarray, categories: tuple[str, ...]) -> CategoryAdjacencyResult:
    """User-confirmed V2.1 null: random pairing of effective-subgraph stubs.

    E=0 remains undefined even in the smoothed display. Same-category edges
    count once in O's diagonal but twice in stub totals and row proportions.
    """
    if len(labels) != len(graph.nodes) or len(set(categories)) != len(categories):
        raise ValueError("Adjacency labels/categories do not match graph identities.")
    values = pd.Series(labels, dtype=object)
    valid = values.notna().to_numpy()
    codes = pd.Categorical(values, categories=categories).codes
    if (codes[valid] < 0).any():
        raise ValueError("Every assigned label must belong to the explicit category vocabulary.")
    size = len(categories)
    observed = np.zeros((size, size), dtype=np.int64)
    expected = np.zeros((size, size), dtype=float)
    total_stubs = np.zeros(size, dtype=np.int64)
    sample_records: list[dict[str, Any]] = []
    retained = 0
    for sample in graph.parameters["sample_ids"] or sorted(graph.nodes.sample_id.unique()):
        edges = graph.edges.loc[graph.edges.sample_id.eq(sample), ["source", "target"]].to_numpy(dtype=int)
        keep = valid[edges].all(axis=1)
        chosen = edges[keep]
        m = len(chosen)
        retained += m
        stubs = np.bincount(codes[chosen].ravel(), minlength=size) if m else np.zeros(size, dtype=np.int64)
        total_stubs += stubs
        if m:
            left, right = np.sort(codes[chosen], axis=1).T
            np.add.at(observed, (left, right), 1)
            frequencies = stubs.astype(float)
            part = np.outer(frequencies, frequencies) / (2 * m - 1)
            np.fill_diagonal(part, frequencies * (frequencies - 1) / (2 * (2 * m - 1)))
            expected += part
        sample_records.append({"sample_id": sample, "retained_edges": m, "omitted_edges": int((~keep).sum()),
                               "stub_counts": dict(zip(categories, stubs.tolist(), strict=True))})
    # O was accumulated in canonical upper-triangle orientation.
    observed += np.triu(observed, 1).T
    ratio = np.full((size, size), np.nan)
    score = np.full((size, size), np.nan)
    np.divide(observed, expected, out=ratio, where=expected > 0)
    score[expected > 0] = np.log2((observed[expected > 0] + .5) / (expected[expected > 0] + .5))
    incidence = observed.copy()
    incidence[np.diag_indices(size)] *= 2
    row_fraction = np.full((size, size), np.nan)
    np.divide(incidence, total_stubs[:, None], out=row_fraction, where=total_stubs[:, None] > 0)
    records = []
    for i, first in enumerate(categories):
        for j in range(i, size):
            records.append({"category_i": first, "category_j": categories[j], "observed": int(observed[i, j]),
                "expected": float(expected[i, j]), "observed_expected": float(ratio[i, j]), "score": float(score[i, j]),
                "expected_defined": bool(expected[i, j] > 0), "pseudocount": .5,
                "edge_fraction": float(observed[i, j] / retained) if retained else np.nan,
                "row_fraction_i": float(row_fraction[i, j]), "row_fraction_j": float(row_fraction[j, i]),
                "stub_i": int(total_stubs[i]), "stub_j": int(total_stubs[j]), "retained_edges": retained})
    node_table = pd.DataFrame({"category": categories,
        "n_cells": [int(values.eq(c).sum()) for c in categories], "stub_count": total_stubs})
    frames = [pd.DataFrame(a, index=pd.Index(categories, name="category"), columns=categories)
              for a in (observed, expected, ratio, score, row_fraction)]
    return CategoryAdjacencyResult(pd.DataFrame(records), node_table, frames[0], frames[1], frames[2], frames[3], frames[4], parameters={
        "null_model": "random pairing of effective-subgraph stubs, independently within each Sample",
        "counting": "one undirected edge per canonical i<=j pair; mirrored off-diagonal matrices, diagonal counted once",
        "retained_edges": retained, "omitted_edges": len(graph.edges) - retained, "sample_details": sample_records,
        "pseudocount": .5, "score": "log2((O+0.5)/(E+0.5)); E=0 masked before smoothing; descriptive, no significance test",
        "row_fraction": "endpoint incidence fraction; same-category Oii contributes 2 stubs",
        "expected_cross": "Si*Sj/(2*m-1)", "expected_same": "Si*(Si-1)/(2*(2*m-1))",
    })


def run_neighborhood_interaction(dataset: SpatialDataset, config: NeighborhoodInteractionConfig, *,
        cancel_event: Event | None = None, progress: Progress | None = None) -> NeighborhoodInteractionResult:
    """One Sample per fit, matching the existing 6.4/Batch sample contract."""
    check_cancel(cancel_event, None)
    for name in ("hop", "n_clusters", "n_init", "max_iter", "max_display_nodes", "max_voronoi_nodes", "max_clusters"):
        require_positive_integer(getattr(config, name), name)
    if config.hop > 3 or config.n_clusters > config.max_clusters:
        raise ValueError("M4 supports hops 1–3 and at most the configured cluster budget; no silent truncation.")
    if type(config.random_seed) is not int or not 0 <= config.random_seed <= 2_147_483_647:
        raise ValueError("Random seed must be an integer in 0..2147483647.")
    if not np.isfinite(config.point_size) or not 0 < config.point_size <= 1000:
        raise ValueError("Point area must be finite and in (0,1000] pt².")
    samples = config.graph.sample_ids or tuple(dataset.sample_values())
    if len(samples) != 1:
        raise ValueError("M4 fits one Sample at a time; select one Sample or use per-Sample Batch.")
    graph_config = config.graph  # Preserve the caller's exact M2 configuration/fingerprint.
    graph = build_cell_graph(dataset, graph_config, cancel_event=cancel_event,
        progress=(lambda value, message: progress(int(value * .2), message)) if progress else None)
    hop = compute_hop_features(graph, config=HopConfig(hops=tuple(range(1, config.hop + 1))), cancel_event=cancel_event,
        progress=(lambda value, message: progress(20 + int(value * .45), message)) if progress else None)
    values = hop.cumulative_proportions[:, -1, :].copy()
    denominators = hop.cumulative_denominators[:, -1]
    valid = denominators > 0
    matrix = values[valid]
    if len(matrix) < config.n_clusters or len(np.unique(matrix, axis=0)) < config.n_clusters:
        raise ValueError(f"聚类数量 {config.n_clusters} 超过有效或不同邻域向量数；请显式减小聚类数量。空邻域不参与拟合。")
    check_cancel(cancel_event, None)
    if progress:
        progress(68, "Fitting selected-hop cumulative composition KMeans")
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=config.n_clusters, random_state=config.random_seed, n_init=config.n_init,
                       max_iter=config.max_iter, algorithm="lloyd").fit(matrix)
    check_cancel(cancel_event, None)
    if len(np.unique(model.labels_)) != config.n_clusters:
        raise ValueError("KMeans did not produce the requested number of nonempty clusters; no fabricated classes returned.")
    order = sorted(range(config.n_clusters), key=lambda i: tuple(model.cluster_centers_[i]))
    mapping = np.empty(config.n_clusters, dtype=int)
    mapping[order] = np.arange(1, config.n_clusters + 1)
    labels = np.zeros(len(values), dtype=int)
    labels[valid] = mapping[model.labels_]
    names = tuple(f"N{i}" for i in range(1, config.n_clusters + 1))
    assigned = np.asarray([f"N{i}" if i else None for i in labels], dtype=object)
    label_table = graph.nodes.copy(deep=True)
    label_table["neighborhood_id"] = labels
    label_table["neighborhood_label"] = [f"N{i}" if i else "Unassigned" for i in labels]
    label_table["valid_neighborhood"] = valid
    features = hop.nodes.copy(deep=True)
    features["cumulative_hop"], features["denominator"] = config.hop, denominators
    for i, cell_type in enumerate(hop.types):
        features[f"count::{cell_type}"] = hop.cumulative_counts[:, -1, i]
        features[f"proportion::{cell_type}"] = values[:, i]
    composition = pd.DataFrame([values[labels == i].mean(axis=0) for i in range(1, config.n_clusters + 1)],
                              index=pd.Index(names, name="neighborhood"), columns=hop.types)
    std = composition.std(axis=0, ddof=0)
    zscore = (composition - composition.mean(axis=0)) / std.where(std > 0, 1.)
    summary = pd.DataFrame({"neighborhood": names, "n_cells": [int((labels == i).sum()) for i in range(1, config.n_clusters + 1)]})
    if progress:
        progress(85, "Counting actual graph edges and degree-preserving stub expectations")
    neighborhood = category_adjacency(graph, assigned, names)
    check_cancel(cancel_event, None)
    celltype = category_adjacency(graph, graph.nodes.cell_type.to_numpy(), hop.types)
    parameters = {"analysis_mode": "neighborhood_clustering_adjacency", "algorithm_version": "m4-stub-null-v1",
        "sample_id": samples[0], "coordinate_unit": dataset.coordinate_unit, "source_path": str(dataset.source_path),
        "source_fingerprint": graph.source_fingerprint, "graph_fingerprint": graph.fingerprint, "hop_fingerprint": hop.fingerprint,
        "graph": deepcopy(graph.parameters), "roi_provenance": deepcopy(config.roi_provenance),
        "config": asdict(replace(config, graph=replace(graph_config, roi_by_sample=None))),
        "feature_definition": "selected h cumulative 1..h proportions ONLY; no concatenation of lower-hop vectors; no scaling for fit",
        "empty_policy": "denominator=0 => NaN proportions, label=0 Unassigned, not fitted; "
                        "incident edges excluded only from neighborhood adjacency",
        "composition_display": "z-score across unweighted cluster-mean proportions, per CellType, ddof=0; "
                               "constant columns => 0; raw means exported",
        "cluster_label_order": "lexicographic centroid, labels local to this fit, no cross-run biological equivalence",
        "kmeans": {"random_seed": config.random_seed, "n_init": config.n_init, "max_iter": config.max_iter,
                   "inertia": float(model.inertia_), "iterations": int(model.n_iter_)},
        "display": {"point_size": config.point_size, "point_size_unit": "pt², display only",
                    "max_display_nodes": config.max_display_nodes, "max_voronoi_nodes": config.max_voronoi_nodes,
                    "seed": config.random_seed, "sampling": "deterministic display preview only; ALL eligible cells used for statistics"},
        "invert_y": bool(dataset.metadata.get("invert_y", False)), "neighborhood_adjacency": neighborhood.parameters,
        "celltype_adjacency": celltype.parameters, "significance_test": "none"}
    warnings = list(hop.warnings)
    if (~valid).any():
        warnings.append(f"{int((~valid).sum())} empty neighborhoods remain Unassigned (0), not zero-vector clusters.")
    if not graph.parameters["roi_wkb"]:
        warnings.append("No explicit ROI; Voronoi display uses eligible-cell bounding-box proxy, not Tissue.")
    check_cancel(cancel_event, None)
    if progress:
        progress(100, "Neighborhood clustering and both adjacency summaries complete")
    return NeighborhoodInteractionResult(graph, hop, label_table, features, composition, zscore, summary,
                                         neighborhood, celltype, parameters, warnings)
