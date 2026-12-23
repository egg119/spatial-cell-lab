"""5.3 aggregation of the unchanged shared M2 graph and shortest-hop results."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import asdict
from threading import Event
from typing import Any

import numpy as np
import pandas as pd

from spatial_protein_app.analysis.cell_graph import Progress, build_cell_graph, check_cancel, require_positive_integer
from spatial_protein_app.analysis.graph_neighborhood import compute_hop_features
from spatial_protein_app.models.cell_connection_results import CellConnectionConfig, CellConnectionResult
from spatial_protein_app.models.cell_graph_results import GraphSafetyLimit
from spatial_protein_app.models.dataset import SpatialDataset


def run_cell_connections(dataset: SpatialDataset, config: CellConnectionConfig, *,
                         cancel_event: Event | None = None, progress: Progress | None = None) -> CellConnectionResult:
    """Build exactly once; summarize each Sample independently without pooling Q."""
    check_cancel(cancel_event, None)
    if (not np.isfinite(config.point_size) or not 0 < config.point_size <= 1000 or
            config.display_hop not in config.hop.hops or config.display_metric not in {"count", "proportion"} or
            config.display_mode not in {"both", "exact", "cumulative"}):
        raise ValueError("Invalid point area, displayed hop, or count/proportion metric.")
    for name in ("max_display_nodes", "max_display_edges", "max_result_samples", "max_summary_rows"):
        require_positive_integer(getattr(config, name), name)
    samples = config.graph.sample_ids or tuple(dataset.sample_values())
    if len(samples) > config.max_result_samples:
        raise GraphSafetyLimit("5.3 multi-panel Sample budget exceeded; select fewer Samples or use per-Sample Batch. No partial result.")
    if type(config.display_seed) is not int or config.display_seed < 0:
        raise ValueError("Display seed must be a nonnegative integer.")
    if config.center_types is not None and (not config.center_types or len(set(config.center_types)) != len(config.center_types)
                                            or any(not isinstance(t, str) for t in config.center_types)):
        raise ValueError("Select a nonempty unique set of statistical center types.")
    available = dataset.frame[config.graph.cell_type_column]
    if config.graph.sample_ids is not None and "sample_id" in dataset.field_mapping:
        available = available[dataset.frame[dataset.field_mapping["sample_id"]].astype(str).isin(config.graph.sample_ids)]
    participating = set(config.graph.participating_types or available.dropna().astype(str).unique())
    centers = tuple(config.center_types or sorted(participating))
    if not set(centers) <= participating:
        raise ValueError("Statistical center types must be a subset of participating graph types; topology is not changed.")
    if config.display_center is not None and config.display_center not in centers:
        raise ValueError("Displayed center must be one of the selected statistical center types.")

    def graph_progress(value: int, message: str) -> None:
        if progress:
            progress(int(value * .35), message)

    def hop_progress(value: int, message: str) -> None:
        if progress:
            progress(35 + int(value * .50), message)

    graph = build_cell_graph(dataset, config.graph, cancel_event=cancel_event, progress=graph_progress)
    hop = compute_hop_features(graph, config=config.hop, cancel_event=cancel_event, progress=hop_progress)
    nodes = graph.nodes
    if not nodes[["node_id", "row_key", "sample_id", "cell_id", "cell_type"]].equals(hop.nodes):
        raise ValueError("Shared graph/hop identity mismatch; do not align on row count alone.")
    selected = nodes.cell_type.isin(centers).to_numpy()
    degree = nodes.loc[selected].copy(deep=True)
    degree["graph_fingerprint"] = graph.fingerprint
    summary_row_budget = degree.groupby(["sample_id", "cell_type"]).ngroups * len(hop.types) * len(hop.hops) * 2
    if summary_row_budget > config.max_summary_rows:
        raise GraphSafetyLimit("5.3 grouped summary row budget exceeded before allocation; select fewer centers/Samples. No truncation.")
    degree_rows, summary_rows = [], []
    for (sample, cell_type), group in degree.groupby(["sample_id", "cell_type"], sort=True):
        check_cancel(cancel_event, None)
        ids = group.node_id.to_numpy(dtype=int)
        values = group.degree.to_numpy(dtype=np.int64)
        degree_rows.append({"sample_id": sample, "center_type": cell_type, "n_cells": len(ids),
            "n_isolated": int((values == 0).sum()), "mean": float(values.mean()), "median": float(np.median(values)),
            "q1": float(np.quantile(values, .25)), "q3": float(np.quantile(values, .75)),
            "min": int(values.min()), "max": int(values.max()), "graph_fingerprint": graph.fingerprint})
        for mode in ("exact", "cumulative"):
            counts = hop.exact_counts if mode == "exact" else hop.cumulative_counts
            denominators = hop.exact_denominators if mode == "exact" else hop.cumulative_denominators
            ratios = hop.exact_proportions if mode == "exact" else hop.cumulative_proportions
            for layer, h in enumerate(hop.hops):
                check_cancel(cancel_event, None)
                den = denominators[ids, layer]
                valid = den > 0
                total = int(den.sum())
                totals = counts[ids, layer].sum(axis=0)
                q = ratios[ids[valid], layer].mean(axis=0) if valid.any() else np.full(len(hop.types), np.nan)
                for column, neighbor in enumerate(hop.types):
                    summary_rows.append({"sample_id": sample, "center_type": cell_type, "hop": h, "mode": mode,
                        "neighbor_type": neighbor, "n_centers": len(ids), "n_valid_centers": int(valid.sum()),
                        "n_empty_centers": int((~valid).sum()), "neighbor_count_sum": int(totals[column]),
                        "denominator_sum": total, "mean_count": float(counts[ids, layer, column].mean()),
                        "mean_cell_proportion": float(q[column]),
                        "pooled_proportion": float(totals[column] / total) if total else np.nan,
                        "graph_fingerprint": graph.fingerprint, "hop_fingerprint": hop.fingerprint})
    degree_columns = ["sample_id", "center_type", "n_cells", "n_isolated", "mean", "median", "q1", "q3", "min", "max",
                      "graph_fingerprint"]
    summary_columns = ["sample_id", "center_type", "hop", "mode", "neighbor_type", "n_centers", "n_valid_centers",
        "n_empty_centers", "neighbor_count_sum", "denominator_sum", "mean_count", "mean_cell_proportion", "pooled_proportion",
        "graph_fingerprint", "hop_fingerprint"]
    summary = pd.DataFrame(summary_rows, columns=summary_columns)
    # The hop contract can be a subset, but direct contacts always require h=1.
    if 1 not in hop.hops:
        raise ValueError("5.3 contact composition requires computed 1-hop; retain all default 1/2/3 layers.")
    contacts = summary.loc[summary.hop.eq(1) & summary["mode"].eq("exact")].copy()
    display: dict[str, Any] = {name: getattr(config, name) for name in (
        "point_size", "display_hop", "display_metric", "display_center", "display_mode",
        "max_display_nodes", "max_display_edges", "display_seed")}
    display["hop_plot"] = "annotated matrices: one per Sample/center type/mode; rows=neighbor types, columns=hops"
    parameters = {"analysis_mode": "cell_connections_khop", "algorithm_version": "cell-connections-aggregation-v1",
        "graph_fingerprint": graph.fingerprint, "hop_fingerprint": hop.fingerprint,
        "source_fingerprint": graph.source_fingerprint, "graph": graph.parameters, "hop": hop.parameters,
        "source_path": str(dataset.source_path), "source_sheet": dataset.sheet_name,
        "roi_provenance": deepcopy(config.roi_provenance),
        "hop_config": asdict(config.hop), "center_types": list(centers), "display": display,
        "aggregation_budgets": {"max_result_samples": config.max_result_samples, "max_summary_rows": config.max_summary_rows},
        "coordinate_unit": str(dataset.coordinate_unit), "sample_ids": list(config.graph.sample_ids or dataset.sample_values()),
        "contact_definition": "spatial graph adjacency degree, NOT physical membrane contact",
        "proportion_default": "mean-cell Q: arithmetic mean over nonempty centers within each Sample/CellType",
        "pooled_proportion": "sum counts / sum denominators, not the default plotted Q",
        "empty_policy": "degree/count 0 retained; proportion NaN; excluded only from proportion mean",
        "display_sampling": "deterministic seed; nodes/edges display only; all eligible cells used for statistics",
        "point_size_unit": "matplotlib base area in pt²; actual area = base * min(1, 2000 / shown sample nodes); no TR-Spa conversion",
        "invert_y": bool(
            dataset.metadata.get("invert_y", False))}
    if progress:
        progress(100, "Cell connections and shortest-hop summaries complete")
    check_cancel(cancel_event, None)
    return CellConnectionResult(graph, hop, degree, pd.DataFrame(degree_rows, columns=degree_columns), contacts,
                                summary, parameters, list(dict.fromkeys(hop.warnings)))


def iter_hop_tables(result: CellConnectionResult, *, direct_only: bool = False, chunk_nodes: int = 2048) -> Iterator[pd.DataFrame]:
    """Bounded long-table materialization; never allocate N×H×T Pandas rows at once."""
    require_positive_integer(chunk_nodes, "chunk_nodes")
    ids = result.degree_table.node_id.to_numpy(dtype=int)
    hop = result.hop
    for start in range(0, len(ids), chunk_nodes):
        chunk = ids[start:start + chunk_nodes]
        for mode in (("exact",) if direct_only else ("exact", "cumulative")):
            counts = hop.exact_counts if mode == "exact" else hop.cumulative_counts
            denominators = hop.exact_denominators if mode == "exact" else hop.cumulative_denominators
            ratios = hop.exact_proportions if mode == "exact" else hop.cumulative_proportions
            for layer, h in enumerate(hop.hops):
                if direct_only and h != 1:
                    continue
                repeats = len(hop.types)
                frame = hop.nodes.iloc[np.repeat(chunk, repeats)].reset_index(drop=True).rename(columns={"cell_type": "center_type"})
                frame["hop"], frame["mode"] = h, mode
                frame["neighbor_type"] = np.tile(hop.types, len(chunk))
                frame["count"] = counts[chunk, layer].ravel()
                frame["denominator"] = np.repeat(denominators[chunk, layer], repeats)
                frame["proportion"] = ratios[chunk, layer].ravel()
                frame["graph_fingerprint"], frame["hop_fingerprint"] = result.graph.fingerprint, hop.fingerprint
                yield frame
