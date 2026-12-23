"""Independent SOM-based region interaction analysis for regular XY neighborhoods."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Event
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.metrics import davies_bouldin_score

from spatial_protein_app import __version__
from spatial_protein_app.analysis.common import SpatialInput
from spatial_protein_app.analysis.neighborhood import NeighborhoodConfig, run_neighborhood
from spatial_protein_app.analysis.populations import PopulationDefinition
from spatial_protein_app.analysis.proximity_common import (
    ProgressCallback,
    cell_ids,
    coordinate_matrix,
    prepare_working_frame,
)
from spatial_protein_app.models.interaction_network_results import InteractionNetworkResult
from spatial_protein_app.models.neighborhood_results import NeighborhoodResult

NeighborhoodSource = Literal["reuse_or_recalculate", "recalculate"]

LOGGER = logging.getLogger("spatial_protein_app.analysis.interaction_network")


@dataclass(frozen=True, slots=True)
class RegionInteractionConfig:
    """Grid-neighborhood, SOM, adjacency, and visualization parameters."""

    sample_id: str
    population_source: str
    populations: tuple[PopulationDefinition, ...]
    radius: float = 50.0
    grid_spacing: float = 25.0
    random_seed: int = 42
    candidate_region_min: int = 1
    candidate_region_max: int = 24
    requested_region_number: int | None = None
    som_epochs: int = 200
    edge_threshold_pct: float = 0.5
    layout_seed: int = 42
    neighborhood_source: NeighborhoodSource = "reuse_or_recalculate"


@dataclass(frozen=True, slots=True)
class SOMFitResult:
    """Deterministic one-dimensional batch-SOM result."""

    labels: np.ndarray
    centroids: np.ndarray
    requested_regions: int
    actual_regions: int
    iterations: int
    quantization_error: float


def fit_batch_som(
    features: np.ndarray,
    n_regions: int,
    *,
    random_seed: int = 42,
    epochs: int = 200,
) -> SOMFitResult:
    """Fit a K-neuron 1D batch SOM directly to neighborhood features.

    Prototypes are initialized along the first principal axis and updated with
    a zero-radius (winner-only) bubble neighborhood. This is an independent,
    deterministic competitive SOM implementation; it does not use a larger
    map followed by a second clustering stage.
    """

    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("SOM features must be a non-empty N×P matrix.")
    if not len(values):
        raise ValueError("SOM requires at least one neighborhood.")
    if not np.isfinite(values).all():
        raise ValueError("SOM features must not contain NaN or infinite values.")
    if isinstance(n_regions, bool) or not isinstance(n_regions, (int, np.integer)):
        raise ValueError("Region number must be an integer.")
    if n_regions < 1 or n_regions > len(values):
        raise ValueError("Region number must be between 1 and the number of neighborhoods.")
    if epochs < 1:
        raise ValueError("SOM epochs must be at least 1.")
    if np.all(values == values[0]):
        return SOMFitResult(
            labels=np.zeros(len(values), dtype=np.int64),
            centroids=values[[0]].copy(),
            requested_regions=int(n_regions),
            actual_regions=1,
            iterations=0,
            quantization_error=0.0,
        )
    centered = values - values.mean(axis=0)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    principal_axis = right_vectors[0].copy()
    largest_loading = int(np.argmax(np.abs(principal_axis)))
    if principal_axis[largest_loading] < 0:
        principal_axis *= -1.0
    quantiles = np.linspace(0.0, 1.0, n_regions + 2)[1:-1]
    feature_quantiles = np.quantile(values, quantiles, axis=0)
    component_weights = feature_quantiles[
        np.argsort((feature_quantiles - values.mean(axis=0)) @ principal_axis)
    ]
    projected_quantiles = np.quantile(centered @ principal_axis, quantiles)
    principal_weights = values.mean(axis=0) + projected_quantiles[:, None] * principal_axis[None, :]
    initializations = [component_weights, principal_weights]
    if random_seed % 2:
        initializations.reverse()
    candidates = [
        _train_batch_som_start(values, initial_weights, principal_axis, epochs)
        for initial_weights in initializations
    ]
    weights, iterations, quantization_error = min(candidates, key=lambda candidate: candidate[2])
    raw_labels = np.argmin(_squared_distances(values, weights), axis=1).astype(np.int64)
    used_nodes = np.unique(raw_labels)
    remap = {int(node): index for index, node in enumerate(used_nodes.tolist())}
    labels = np.fromiter((remap[int(label)] for label in raw_labels), dtype=np.int64, count=len(raw_labels))
    centroids = np.vstack([values[labels == label].mean(axis=0) for label in range(len(used_nodes))])
    return SOMFitResult(labels, centroids, int(n_regions), len(used_nodes), iterations, quantization_error)


def evaluate_som_region_range(
    features: np.ndarray,
    candidate_region_min: int,
    candidate_region_max: int,
    *,
    random_seed: int = 42,
    epochs: int = 200,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> pd.DataFrame:
    """Evaluate candidate SOM sizes with Davies–Bouldin lower-is-better scores."""

    values = np.asarray(features, dtype=np.float64)
    if candidate_region_min < 1 or candidate_region_max < candidate_region_min:
        raise ValueError("Candidate region range must start at 1 and end at or above its start.")
    rows: list[dict[str, Any]] = []
    candidates = list(range(candidate_region_min, candidate_region_max + 1))
    for position, candidate in enumerate(candidates, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break
        if candidate > len(values):
            rows.append(
                {
                    "region_number": candidate,
                    "actual_regions": np.nan,
                    "davies_bouldin_score": np.nan,
                    "status": "insufficient_neighborhoods",
                }
            )
        else:
            fitted = fit_batch_som(values, candidate, random_seed=random_seed, epochs=epochs)
            if candidate == 1:
                score = np.nan
                status = "single_region_db_not_defined"
            elif fitted.actual_regions < 2 or fitted.actual_regions >= len(values):
                score = np.nan
                status = "score_not_applicable"
            else:
                score = float(davies_bouldin_score(values, fitted.labels))
                status = "ok"
            rows.append(
                {
                    "region_number": candidate,
                    "actual_regions": fitted.actual_regions,
                    "davies_bouldin_score": score,
                    "training_iterations": fitted.iterations,
                    "quantization_error": fitted.quantization_error,
                    "status": status,
                }
            )
        if progress:
            progress(int(100 * position / len(candidates)), f"Evaluated {candidate} SOM regions")
    return pd.DataFrame(rows)


def compute_region_interactions(
    assignments: pd.DataFrame,
    interaction_radius: float,
    *,
    region_column: str = "region_id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute CytoMAP-style radius neighbors, local fractions, and interactions.

    Matrix rows are neighboring Regions and columns are the Region containing
    the center neighborhood. Percentages are means of per-center local
    fractions, so the directional matrix is deliberately not symmetrized.
    """

    if not np.isfinite(interaction_radius) or interaction_radius <= 0:
        raise ValueError("Interaction radius must be a positive finite number.")
    required = {"neighborhood_id", "center_x", "center_y", region_column}
    if not required <= set(assignments.columns):
        raise ValueError(f"Region assignments require columns: {', '.join(sorted(required))}.")
    if assignments.empty:
        raise ValueError("Region assignments are empty.")
    coordinate_columns = ["center_x", "center_y"]
    if "center_z" in assignments.columns:
        coordinate_columns.append("center_z")
    coordinates = assignments[coordinate_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if len(coordinate_columns) == 3 and not np.isfinite(coordinates[:, 2]).any():
        coordinates[:, 2] = 0.0
    if not np.isfinite(coordinates).all():
        raise ValueError("Region-assignment grid coordinates must all be finite.")
    regions = assignments[region_column].astype(str).to_numpy()
    labels = sorted(set(regions.tolist()), key=_region_sort_key)
    label_positions = {label: position for position, label in enumerate(labels)}
    region_codes = np.fromiter((label_positions[str(region)] for region in regions), dtype=np.int64)
    local_counts = np.zeros((len(assignments), len(labels)), dtype=np.int64)
    candidate_neighbors = cytomap_region_neighbors(coordinates, interaction_radius)
    for center_index, neighbors in enumerate(candidate_neighbors):
        if neighbors.size:
            local_counts[center_index] = np.bincount(region_codes[neighbors], minlength=len(labels))
    neighbor_totals = local_counts.sum(axis=1)
    local_fractions = np.zeros_like(local_counts, dtype=np.float64)
    has_neighbors = neighbor_totals > 0
    local_fractions[has_neighbors] = local_counts[has_neighbors] / neighbor_totals[has_neighbors, None]
    local = assignments[["neighborhood_id", "center_x", "center_y", region_column]].reset_index(drop=True).copy()
    local["interaction_neighbor_count"] = neighbor_totals
    for position, label in enumerate(labels):
        local[f"{label}_neighbor_count"] = local_counts[:, position]
        local[f"{label}_local_fraction"] = local_fractions[:, position]
    raw_matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    interaction = np.zeros((len(labels), len(labels)), dtype=np.float64)
    for center_region in range(len(labels)):
        centers = region_codes == center_region
        raw_matrix[:, center_region] = local_counts[centers].sum(axis=0)
        interaction[:, center_region] = local_fractions[centers].mean(axis=0) * 100.0
    raw = pd.DataFrame(raw_matrix, index=labels, columns=labels)
    percentages = pd.DataFrame(interaction, index=labels, columns=labels)
    return local, raw, percentages


def cytomap_region_neighbors(coordinates: np.ndarray, interaction_radius: float) -> list[np.ndarray]:
    """Return inclusive-radius RSN neighbors after excluding every same-XY center."""

    centers = np.asarray(coordinates, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] not in {2, 3} or not len(centers):
        raise ValueError("RSN coordinates must be a non-empty N×2 or N×3 matrix.")
    if not np.isfinite(centers).all():
        raise ValueError("RSN coordinates must all be finite.")
    if not np.isfinite(interaction_radius) or interaction_radius <= 0:
        raise ValueError("Interaction radius must be a positive finite number.")
    tree = cKDTree(centers)
    candidates = tree.query_ball_point(centers, interaction_radius)
    neighbors: list[np.ndarray] = []
    for center_index, candidate_indices in enumerate(candidates):
        indices = np.asarray(candidate_indices, dtype=np.int64)
        if indices.size:
            same_xy = np.all(centers[indices, :2] == centers[center_index, :2], axis=1)
            indices = indices[~same_xy]
        neighbors.append(indices)
    return neighbors


def threshold_network_edges(interaction_percentage: pd.DataFrame, threshold_pct: float) -> pd.DataFrame:
    """Return one undirected edge per lower-triangle matrix value above threshold."""

    if not np.isfinite(threshold_pct) or threshold_pct < 0:
        raise ValueError("Edge threshold must be a finite percentage greater than or equal to zero.")
    labels = list(interaction_percentage.index)
    if labels != list(interaction_percentage.columns):
        raise ValueError("Interaction matrix labels must match on rows and columns.")
    values = interaction_percentage.to_numpy(dtype=np.float64)
    threshold_fraction = threshold_pct / 100.0
    rows: list[dict[str, Any]] = []
    for row_position in range(1, len(labels)):
        for column_position in range(row_position):
            weight_pct = float(values[row_position, column_position])
            weight_fraction = weight_pct / 100.0
            if np.isfinite(weight_fraction) and weight_fraction >= threshold_fraction:
                rows.append(
                    {
                        "region_a": labels[column_position],
                        "region_b": labels[row_position],
                        "interaction_pct": weight_pct,
                        "matrix_row": labels[row_position],
                        "matrix_column": labels[column_position],
                    }
                )
    return pd.DataFrame(rows, columns=["region_a", "region_b", "interaction_pct", "matrix_row", "matrix_column"])


def align_region_labels_by_composition(
    reference_centroids: pd.DataFrame,
    software_centroids: pd.DataFrame,
    feature_columns: list[str],
    *,
    label_column: str = "region_id",
) -> dict[str, str]:
    """Align permuted region labels by minimum composition-centroid distance."""

    required = {label_column, *feature_columns}
    if not required <= set(reference_centroids.columns) or not required <= set(software_centroids.columns):
        raise ValueError("Both centroid tables require the label and requested feature columns.")
    reference = reference_centroids[feature_columns].to_numpy(dtype=np.float64)
    software = software_centroids[feature_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(reference).all() or not np.isfinite(software).all():
        raise ValueError("Composition centroids must all be finite.")
    costs = np.sqrt(_squared_distances(reference, software))
    reference_rows, software_rows = linear_sum_assignment(costs)
    reference_labels = reference_centroids[label_column].astype(str).tolist()
    software_labels = software_centroids[label_column].astype(str).tolist()
    return {
        reference_labels[int(reference_row)]: software_labels[int(software_row)]
        for reference_row, software_row in zip(reference_rows, software_rows, strict=True)
    }


def cytomap_region_reorder(
    original_region_ids: np.ndarray,
    raw_phenotype_counts: np.ndarray,
    n_regions: int,
) -> tuple[np.ndarray, dict[int, int], np.ndarray]:
    """Reorder 1-based SOM labels by CytoMAP's ascending raw-count first occurrence."""

    region_ids = np.asarray(original_region_ids, dtype=np.int64)
    raw_counts = np.asarray(raw_phenotype_counts, dtype=np.float64)
    if region_ids.ndim != 1 or raw_counts.ndim != 2 or len(region_ids) != len(raw_counts):
        raise ValueError("Region reorder requires N labels and an N×P raw phenotype-count matrix.")
    if n_regions < 1 or np.any(region_ids < 1) or np.any(region_ids > n_regions):
        raise ValueError("Original SOM Region IDs must be in the inclusive range 1..K.")
    if not np.isfinite(raw_counts).all():
        raise ValueError("Raw phenotype counts for Region reorder must be finite.")
    color_sort_values = raw_counts.sum(axis=1)
    sorted_rows = np.argsort(color_sort_values, kind="stable")
    ordered_original_ids: list[int] = []
    for region_id in region_ids[sorted_rows]:
        value = int(region_id)
        if value not in ordered_original_ids:
            ordered_original_ids.append(value)
    ordered_original_ids.extend(
        region_id for region_id in range(1, n_regions + 1) if region_id not in ordered_original_ids
    )
    mapping = {original_id: ordered_id for ordered_id, original_id in enumerate(ordered_original_ids, start=1)}
    reordered = np.fromiter((mapping[int(value)] for value in region_ids), dtype=np.int64, count=len(region_ids))
    return reordered, mapping, color_sort_values


def run_region_interaction_network(
    data: SpatialInput,
    config: RegionInteractionConfig,
    *,
    existing_neighborhood: NeighborhoodResult | None = None,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> InteractionNetworkResult:
    """Build composition-derived tissue Regions and their radius-neighbor network."""

    _validate_config(config)
    warnings: list[str] = []
    neighborhood, source_used = _resolve_neighborhood(
        data,
        config,
        existing_neighborhood,
        cancel_event=cancel_event,
        progress=_scaled_progress(progress, 2, 25),
    )
    sample_table = neighborhood.table.loc[neighborhood.table["sample_id"].astype(str).eq(config.sample_id)].copy()
    assignment_columns = ["sample_id", "neighborhood_id", "center_x", "center_y", "center_z", "n_cells"]
    assignments = sample_table[assignment_columns].copy().reset_index(drop=True)
    n_cells = pd.to_numeric(assignments["n_cells"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.any(n_cells > 0):
        raise ValueError("No non-empty grid neighborhoods are available for Region clustering.")
    composition_columns: list[str] = []
    count_columns: list[str] = []
    for population in config.populations:
        columns = neighborhood.population_columns.get(population.label)
        if columns is None:
            raise ValueError(f"Neighborhood result does not contain population: {population.label}")
        count_column = columns["count"]
        fraction_column = columns["fraction"]
        composition_column = f"{fraction_column.removesuffix('_fraction')}_composition"
        counts = pd.to_numeric(sample_table[count_column], errors="coerce").to_numpy(dtype=np.float64)
        compositions = np.full(len(assignments), np.nan, dtype=np.float64)
        np.divide(counts, n_cells, out=compositions, where=n_cells > 0)
        assignments[count_column] = counts
        assignments[composition_column] = compositions
        count_columns.append(count_column)
        composition_columns.append(composition_column)
    finite_features = np.isfinite(assignments[composition_columns].to_numpy(dtype=np.float64)).all(axis=1)
    cluster_mask = (n_cells > 0) & finite_features
    excluded_feature_rows = int(((n_cells > 0) & ~finite_features).sum())
    if excluded_feature_rows:
        warnings.append(f"Excluded {excluded_feature_rows:,} neighborhoods with non-finite composition features.")
    cluster_rows = assignments.loc[cluster_mask].copy()
    features = cluster_rows[composition_columns].to_numpy(dtype=np.float64)
    if not len(features):
        raise ValueError("No finite Region composition features are available.")
    if progress:
        progress(28, "Evaluating SOM region counts")
    db_table = evaluate_som_region_range(
        features,
        config.candidate_region_min,
        config.candidate_region_max,
        random_seed=config.random_seed,
        epochs=config.som_epochs,
        cancel_event=cancel_event,
        progress=_scaled_progress(progress, 28, 66),
    )
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Region interaction analysis was cancelled.")
    if config.requested_region_number is None:
        valid_scores = db_table.loc[np.isfinite(db_table["davies_bouldin_score"].to_numpy(dtype=np.float64))]
        if valid_scores.empty:
            selected_regions = 1
            warnings.append("Davies–Bouldin selection was not applicable; one Region was used.")
        else:
            selected_regions = int(valid_scores.loc[valid_scores["davies_bouldin_score"].idxmin(), "region_number"])
        selection_method = "minimum Davies-Bouldin score"
    else:
        selected_regions = config.requested_region_number
        selection_method = "manual"
    fitted = fit_batch_som(features, selected_regions, random_seed=config.random_seed, epochs=config.som_epochs)
    original_region_ids = fitted.labels + 1
    ordered_region_ids, reorder_mapping, color_sort_values = cytomap_region_reorder(
        original_region_ids,
        cluster_rows[count_columns].to_numpy(dtype=np.float64),
        selected_regions,
    )
    assignments["original_region_id"] = np.zeros(len(assignments), dtype=np.int64)
    assignments["cytomap_ordered_region_id"] = np.zeros(len(assignments), dtype=np.int64)
    assignments["color_sort_value"] = assignments[count_columns].sum(axis=1)
    cluster_indices = np.flatnonzero(cluster_mask)
    assignments.loc[cluster_indices, "original_region_id"] = original_region_ids
    assignments.loc[cluster_indices, "cytomap_ordered_region_id"] = ordered_region_ids
    assignments.loc[cluster_indices, "color_sort_value"] = color_sort_values
    assignments["region_id"] = assignments["cytomap_ordered_region_id"].map(lambda value: f"R{int(value)}")
    actual_labels = sorted(assignments["region_id"].unique().tolist(), key=_region_sort_key)
    if fitted.actual_regions != selected_regions:
        warnings.append(
            f"Requested {selected_regions} SOM Regions but obtained {fitted.actual_regions} populated labels."
        )
    interaction_radius, center_distance = _cytomap_interaction_radius(sample_table)
    if progress:
        progress(72, "Computing radius-based Region interactions")
    local_interactions, raw_adjacency, interaction = compute_region_interactions(
        assignments,
        interaction_radius,
    )
    local_columns = [
        column
        for column in local_interactions.columns
        if column not in {"neighborhood_id", "center_x", "center_y", "region_id"}
    ]
    assignments = assignments.join(local_interactions[local_columns])
    network_edges = threshold_network_edges(interaction, config.edge_threshold_pct)
    edge_debug_lines = [
        f"{left}-{right} {weight:.6g}%"
        for left, right, weight in zip(
            network_edges["region_a"].astype(str),
            network_edges["region_b"].astype(str),
            pd.to_numeric(network_edges["interaction_pct"], errors="coerce").to_numpy(dtype=np.float64),
            strict=True,
        )
    ]
    LOGGER.info(
        "Region Interaction Network edge list (lower triangle, threshold %.6g%%):\n%s",
        config.edge_threshold_pct,
        "\n".join(edge_debug_lines) if edge_debug_lines else "(no retained edges)",
    )
    region_summary = _region_summary(assignments, composition_columns)
    cell_display_regions = _assign_cells_to_display_regions(data, config.sample_id, assignments)
    summary = pd.DataFrame(
        [
            {
                "sample_id": config.sample_id,
                "neighborhood_count": len(sample_table),
                "non_empty_neighborhoods": int(cluster_mask.sum()),
                "empty_or_unassigned_neighborhoods": int(assignments["cytomap_ordered_region_id"].eq(0).sum()),
                "selected_region_number": selected_regions,
                "actual_som_region_count": fitted.actual_regions,
                "displayed_region_count_including_r0": len(actual_labels),
                "actual_region_labels": ", ".join(actual_labels),
                "edge_count": len(network_edges),
            }
        ]
    )
    db_region_numbers = db_table["region_number"].to_numpy(dtype=np.int64)
    db_scores = db_table["davies_bouldin_score"].to_numpy(dtype=np.float64)
    db_values = {
        str(int(region_number)): None if not np.isfinite(score) else float(score)
        for region_number, score in zip(db_region_numbers, db_scores, strict=True)
    }
    parameters: dict[str, Any] = {
        "analysis": "interaction_network",
        "sample": config.sample_id,
        "population_source": config.population_source,
        "populations": [population.label for population in config.populations],
        "dimensions": "2d",
        "radius": float(config.radius),
        "grid_spacing": float(config.grid_spacing),
        "neighborhood_source": source_used,
        "region_feature": "composition",
        "region_feature_columns": composition_columns,
        "feature_matrix_shape": [int(features.shape[0]), int(features.shape[1])],
        "composition_min": float(np.min(features)),
        "composition_max": float(np.max(features)),
        "region_algorithm": "independent 1D batch SOM; K neurons",
        "som_topology": [selected_regions, 1],
        "som_epochs": config.som_epochs,
        "som_training_iterations": fitted.iterations,
        "som_learning_rate": 1.0,
        "som_neighborhood_function": "zero-radius winner-only bubble",
        "som_initialization": (
            "component-wise and principal-axis quantile starts; lowest quantization error retained; "
            "random seed resolves exact fit ties"
        ),
        "som_quantization_error": fitted.quantization_error,
        "feature_scaling": "none; composition values are population_count / n_cells",
        "random_seed": config.random_seed,
        "candidate_region_range": [config.candidate_region_min, config.candidate_region_max],
        "davies_bouldin_values": db_values,
        "requested_region_number": config.requested_region_number,
        "region_selection_method": selection_method,
        "selected_region_number": selected_regions,
        "actual_som_region_count": fitted.actual_regions,
        "actual_region_labels": actual_labels,
        "empty_region_label": "R0",
        "region_label_semantics": "R0=empty/unassigned full-grid center; R1..RK=1-based reordered SOM Regions",
        "region_reorder": {str(original): ordered for original, ordered in reorder_mapping.items()},
        "full_rsn_count": len(assignments),
        "non_empty_rsn_count": int(cluster_mask.sum()),
        "empty_or_unassigned_rsn_count": int(assignments["cytomap_ordered_region_id"].eq(0).sum()),
        "region_sizes": dict(zip(region_summary["region_id"], region_summary["n_neighborhoods"], strict=True)),
        "cell_display_assignment": "nearest non-empty RSN center in XY; visualization only",
        "cell_display_count": len(cell_display_regions),
        "interaction_center_distance": center_distance,
        "interaction_radius": interaction_radius,
        "adjacency_definition": (
            "CytoMAP-style center-radius neighbors: distance <= 2 × distance between the first two RSN centers; "
            "same-XY center excluded"
        ),
        "raw_adjacency_definition": "summed neighbor Region counts; row i neighbors column-center Region j",
        "interaction_normalization": (
            "per-center Region neighbor fractions, then mean over centers in each column Region; multiplied by 100"
        ),
        "interaction_column_sums": {
            str(column): float(interaction[column].sum()) for column in interaction.columns
        },
        "edge_threshold": float(config.edge_threshold_pct),
        "edge_threshold_fraction": float(config.edge_threshold_pct / 100.0),
        "network_edge_selection": (
            "lower triangle only (matrix row > column); interaction fraction >= UI percentage / 100"
        ),
        "network_edge_debug_lines": edge_debug_lines,
        "network_edges": network_edges.to_dict(orient="records"),
        "network_layout": "networkx spring_layout",
        "layout_seed": config.layout_seed,
        "visualization_style": "cytomap_compatible",
        "region_colormap": "cytomap_region",
        "interaction_colormap": "cytomap_redblue",
        "interaction_color_vmin": float(np.nanmin(interaction.to_numpy(dtype=np.float64))),
        "interaction_color_vmax": float(np.nanmax(interaction.to_numpy(dtype=np.float64))),
        "software_version": __version__,
        "created_at": datetime.now(UTC).isoformat(),
        "warnings": warnings,
    }
    if progress:
        progress(100, "Region interaction network complete")
    return InteractionNetworkResult(
        region_assignments=assignments,
        cell_display_regions=cell_display_regions,
        region_summary=region_summary,
        davies_bouldin=db_table,
        raw_adjacency=raw_adjacency,
        interaction_percentage=interaction,
        network_edges=network_edges,
        summary=summary,
        parameters=parameters,
        warnings=warnings,
    )


def _assign_cells_to_display_regions(
    data: SpatialInput,
    sample_id: str,
    assignments: pd.DataFrame,
) -> pd.DataFrame:
    """Assign finite-coordinate cells to the nearest non-empty RSN Region for display only."""

    frame, mapping = prepare_working_frame(data, [sample_id])
    coordinates, valid_coordinates, _, _ = coordinate_matrix(frame, mapping, "2d", "normal")
    valid_frame = frame.loc[valid_coordinates].copy()
    cell_coordinates = coordinates[valid_coordinates]
    non_empty = assignments.loc[
        pd.to_numeric(assignments["n_cells"], errors="coerce").gt(0)
        & assignments["region_id"].astype(str).ne("R0")
    ].copy()
    if non_empty.empty:
        raise ValueError("Cell display assignment requires at least one non-empty RSN Region center.")
    center_coordinates = non_empty[["center_x", "center_y"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(center_coordinates).all():
        raise ValueError("Non-empty RSN Region centers must have finite XY coordinates for display assignment.")
    distances, nearest_indices = cKDTree(center_coordinates).query(cell_coordinates, k=1)
    nearest = non_empty.iloc[np.asarray(nearest_indices, dtype=np.int64)].reset_index(drop=True)
    sample_column = mapping["sample_id"]
    return pd.DataFrame(
        {
            "sample_id": valid_frame[sample_column].astype(str).to_numpy(),
            "cell_id": cell_ids(valid_frame, mapping),
            "x": cell_coordinates[:, 0],
            "y": cell_coordinates[:, 1],
            "display_region_id": nearest["region_id"].astype(str).to_numpy(),
            "display_neighborhood_id": nearest["neighborhood_id"].astype(str).to_numpy(),
            "display_center_distance": np.asarray(distances, dtype=np.float64),
        }
    )


def _resolve_neighborhood(
    data: SpatialInput,
    config: RegionInteractionConfig,
    existing: NeighborhoodResult | None,
    *,
    cancel_event: Event | None,
    progress: ProgressCallback | None,
) -> tuple[NeighborhoodResult, str]:
    if config.neighborhood_source == "reuse_or_recalculate" and existing is not None and _neighborhood_matches(existing, config):
        return existing, "reused_matching_grid_neighborhood_result"
    source = "recalculated"
    if config.neighborhood_source == "reuse_or_recalculate":
        source = "recalculated_no_matching_existing_result"
    result = run_neighborhood(
        data,
        NeighborhoodConfig(
            center_mode="grid",
            populations=config.populations,
            radius=config.radius,
            sample_ids=[config.sample_id],
            dimensions="2d",
            grid_spacing=config.grid_spacing,
        ),
        cancel_event=cancel_event,
        progress=progress,
    )
    return result, source


def _neighborhood_matches(result: NeighborhoodResult, config: RegionInteractionConfig) -> bool:
    parameters = result.parameters
    labels = [population.label for population in config.populations]
    samples = set(result.table.get("sample_id", pd.Series(dtype=str)).astype(str).unique().tolist())
    return bool(
        parameters.get("center_mode") == "grid"
        and parameters.get("coordinate_dimensions") == "2d"
        and np.isclose(float(parameters.get("radius", np.nan)), config.radius)
        and np.isclose(float(parameters.get("grid_spacing", np.nan)), config.grid_spacing)
        and list(parameters.get("populations", [])) == labels
        and samples == {config.sample_id}
    )


def _region_summary(assignments: pd.DataFrame, composition_columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total = len(assignments)
    for region_id, group in assignments.groupby("region_id", sort=False):
        row: dict[str, Any] = {
            "region_id": region_id,
            "n_neighborhoods": len(group),
            "fraction_of_neighborhoods": len(group) / total,
            "mean_n_cells": float(pd.to_numeric(group["n_cells"], errors="coerce").mean()),
        }
        for column in composition_columns:
            row[f"mean_{column}"] = float(pd.to_numeric(group[column], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("region_id", key=lambda values: values.map(_region_sort_key)).reset_index(drop=True)


def _cytomap_interaction_radius(sample_table: pd.DataFrame) -> tuple[float, float]:
    """Return twice the XYZ distance between the first two RSN centers."""

    if len(sample_table) < 2:
        raise ValueError("At least two RSN neighborhood centers are required to derive interaction radius.")
    coordinate_columns = ["center_x", "center_y"]
    if "center_z" in sample_table.columns:
        coordinate_columns.append("center_z")
    first_two = sample_table.iloc[:2][coordinate_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if len(coordinate_columns) == 3 and not np.isfinite(first_two[:, 2]).all():
        first_two[:, 2] = 0.0
    if not np.isfinite(first_two).all():
        raise ValueError("The first two RSN centers must have finite coordinates.")
    center_distance = float(np.linalg.norm(first_two[1] - first_two[0]))
    if center_distance <= 0:
        raise ValueError("The first two RSN centers must have different coordinates.")
    return 2.0 * center_distance, center_distance


def _validate_config(config: RegionInteractionConfig) -> None:
    if len(config.populations) < 2:
        raise ValueError("Select at least two populations for Region composition.")
    if len({population.label for population in config.populations}) != len(config.populations):
        raise ValueError("Region populations must be unique.")
    if any(population.column != config.population_source for population in config.populations):
        raise ValueError("All Region populations must use the selected population source.")
    if not np.isfinite(config.radius) or config.radius <= 0:
        raise ValueError("Radius must be a positive finite number.")
    if not np.isfinite(config.grid_spacing) or config.grid_spacing <= 0:
        raise ValueError("Grid spacing must be a positive finite number.")
    if config.candidate_region_min < 1 or config.candidate_region_max < config.candidate_region_min:
        raise ValueError("Candidate Region range is invalid.")
    if config.requested_region_number is not None and config.requested_region_number < 1:
        raise ValueError("Requested Region number must be at least 1.")
    if config.som_epochs < 1:
        raise ValueError("SOM epochs must be at least 1.")
    if not np.isfinite(config.edge_threshold_pct) or config.edge_threshold_pct < 0:
        raise ValueError("Edge threshold must be a finite non-negative percentage.")
    if config.neighborhood_source not in {"reuse_or_recalculate", "recalculate"}:
        raise ValueError("Unknown neighborhood source mode.")


def _train_batch_som_start(
    values: np.ndarray,
    initial_weights: np.ndarray,
    principal_axis: np.ndarray,
    epochs: int,
) -> tuple[np.ndarray, int, float]:
    """Train one deterministic SOM initialization and return its quantization error."""

    weights = initial_weights.copy()
    iterations = 0
    for epoch in range(epochs):
        best_nodes = np.argmin(_squared_distances(values, weights), axis=1)
        updated = weights.copy()
        for node in range(len(weights)):
            members = best_nodes == node
            if np.any(members):
                updated[node] = values[members].mean(axis=0)
        updated = updated[np.argsort((updated - values.mean(axis=0)) @ principal_axis)]
        iterations = epoch + 1
        if np.allclose(updated, weights, rtol=0.0, atol=1e-12):
            weights = updated
            break
        weights = updated
    minimum_distances = np.min(_squared_distances(values, weights), axis=1)
    quantization_error = float(np.mean(np.sqrt(minimum_distances)))
    return weights, iterations, quantization_error


def _squared_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_squared = np.sum(left**2, axis=1, keepdims=True)
    right_squared = np.sum(right**2, axis=1)[None, :]
    distances: np.ndarray = np.maximum(left_squared + right_squared - 2.0 * left @ right.T, 0.0)
    return distances


def _scaled_progress(
    progress: ProgressCallback | None,
    lower: int,
    upper: int,
) -> ProgressCallback | None:
    if progress is None:
        return None

    def report(value: int, message: str) -> None:
        progress(int(lower + (upper - lower) * value / 100), message)

    return report


def _region_sort_key(value: Any) -> tuple[int, str]:
    text = str(value)
    if text.startswith("R") and text[1:].isdigit():
        return int(text[1:]), text
    return 2**31 - 1, text
