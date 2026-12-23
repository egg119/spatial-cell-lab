"""Direction-preserving nearest-population distance analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event

import numpy as np
import pandas as pd

from spatial_protein_app.analysis.common import SpatialInput
from spatial_protein_app.analysis.populations import PopulationDefinition, population_mask
from spatial_protein_app.analysis.proximity_common import (
    AnalysisMode,
    CoordinateDimensions,
    ProgressCallback,
    base_parameters,
    cell_ids,
    coordinate_matrix,
    describe_values,
    prepare_working_frame,
)
from spatial_protein_app.analysis.spatial_index import SpatialIndex
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.spatial_results import NearestNeighborResult


@dataclass(frozen=True, slots=True)
class NearestNeighborConfig:
    """Explicit populations, dimensions, samples, and compatibility behavior."""

    source_population: PopulationDefinition
    target_population: PopulationDefinition
    sample_ids: list[str] | None = None
    dimensions: CoordinateDimensions = "3d"
    mode: AnalysisMode = "cytomap_compatibility"
    # Retained for compatibility with older callers and saved configurations.
    # Identical source rows are now always excluded by the analysis definition.
    exclude_self: bool = True
    marker_size: float = field(default=5.0, kw_only=True)
    log_x: bool = field(default=False, kw_only=True)
    display_clipping: bool = field(default=True, kw_only=True)


def run_nearest_neighbor(
    data: SpatialInput,
    config: NearestNeighborConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> NearestNeighborResult:
    """Compute each source cell's exact Euclidean distance to its nearest target."""

    if not np.isfinite(config.marker_size) or not 0 < config.marker_size <= 1000:
        raise ValueError("Cell point size must be finite and in (0,1000]; this is a display-only parameter.")
    frame, mapping = prepare_working_frame(data, config.sample_ids)
    phenotype_sources = {config.source_population.column, config.target_population.column} - {None}
    if len(phenotype_sources) > 1:
        raise ValueError("Source and target populations must use the same phenotype source column.")
    sample_column = mapping["sample_id"]
    sample_names = frame[sample_column].dropna().astype(str).unique().tolist()
    tables: list[pd.DataFrame] = []
    pairs: list[pd.DataFrame] = []
    context: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    warnings: list[str] = []
    cytomap_zero_exclusion = config.mode == "cytomap_compatibility"
    effective_self_exclusion = True
    for sample_number, sample_name in enumerate(sample_names, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break
        if progress:
            progress(int(5 + 85 * (sample_number - 1) / max(1, len(sample_names))), f"Indexing sample {sample_name}")
        sample = frame.loc[frame[sample_column].astype(str).eq(sample_name)].copy()
        coordinates, valid_coordinates, display_z, coordinate_warning = coordinate_matrix(
            sample, mapping, config.dimensions, config.mode
        )
        if coordinate_warning and coordinate_warning not in warnings:
            warnings.append(coordinate_warning)
        source_selected = population_mask(sample, config.source_population).to_numpy(dtype=bool) & valid_coordinates
        target_selected = population_mask(sample, config.target_population).to_numpy(dtype=bool) & valid_coordinates
        if not source_selected.any():
            warnings.append(f"Sample {sample_name} contains no valid source cells; it was skipped.")
            continue
        source = sample.loc[source_selected]
        source_coordinates = coordinates[source_selected]
        source_keys = source["_spatial_row_key"].to_numpy(dtype=np.int64)
        target = sample.loc[target_selected]
        target_coordinates = coordinates[target_selected]
        target_keys = target["_spatial_row_key"].to_numpy(dtype=np.int64)
        index = SpatialIndex(target_coordinates, target_keys)
        nearest = index.nearest(
            source_coordinates,
            source_keys,
            exclude_self=effective_self_exclusion,
            exclude_all_zero_when_query_is_target=cytomap_zero_exclusion,
        )
        source_ids = cell_ids(source, mapping)
        target_ids = cell_ids(target, mapping)
        nearest_ids = np.full(len(source), None, dtype=object)
        matched = nearest.target_positions >= 0
        nearest_ids[matched] = target_ids[nearest.target_positions[matched]]
        x_column = mapping["x"]
        y_column = mapping["y"]
        table = pd.DataFrame(
            {
                "sample_id": sample_name,
                "cell_id": source_ids,
                "x": pd.to_numeric(source[x_column], errors="coerce").to_numpy(dtype=np.float64),
                "y": pd.to_numeric(source[y_column], errors="coerce").to_numpy(dtype=np.float64),
                "z": display_z[source_selected],
                "source_type": config.source_population.label,
                "target_type": config.target_population.label,
                "nearest_target_cell_id": nearest_ids,
                "nearest_distance": nearest.distances,
            }
        )
        tables.append(table)
        # Capture the exact index-selected endpoint now; do not join by CellID
        # later (IDs can repeat, be absent, or recur in another Sample).
        target_xy = np.full((len(source), 2), np.nan)
        target_row_keys = np.full(len(source), -1, dtype=np.int64)
        target_xy[matched] = target_coordinates[nearest.target_positions[matched], :2]
        target_row_keys[matched] = target_keys[nearest.target_positions[matched]]
        pairs.append(pd.DataFrame({
            "sample_id": sample_name, "source_row_key": source_keys, "target_row_key": target_row_keys,
            "source_x": table.x.to_numpy(), "source_y": table.y.to_numpy(),
            "target_x": target_xy[:, 0], "target_y": target_xy[:, 1],
        }))
        phenotype = next(iter(phenotype_sources), None)
        labels = (sample[phenotype].astype("string").fillna("Unlabelled").to_numpy()
                  if phenotype is not None else np.full(len(sample), "All cells"))
        context.append(pd.DataFrame({
            "sample_id": sample_name, "row_key": sample.loc[valid_coordinates, "_spatial_row_key"].to_numpy(),
            "x": coordinates[valid_coordinates, 0], "y": coordinates[valid_coordinates, 1],
            "cell_type": labels[valid_coordinates], "is_source": source_selected[valid_coordinates],
            "is_target": target_selected[valid_coordinates],
        }))
        finite_distances = nearest.distances[np.isfinite(nearest.distances)]
        summaries.append({
            "sample_id": sample_name, "source_A": config.source_population.label, "target_B": config.target_population.label,
            "source_cells": len(source), "target_cells": len(target), "valid_N": len(finite_distances),
            "mean_nearest_distance": float(np.mean(finite_distances)) if len(finite_distances) else np.nan,
            "median_nearest_distance": float(np.median(finite_distances)) if len(finite_distances) else np.nan,
        })
        if not len(target):
            warnings.append(f"Sample {sample_name} contains no valid target cells; distances are NaN.")
    if not tables:
        raise ValueError("No valid source cells were available for nearest-neighbor analysis.")
    result_table = pd.concat(tables, ignore_index=True)
    parameters = base_parameters(
        data,
        mapping,
        analysis="nearest_neighbor",
        mode=config.mode,
        dimensions=config.dimensions,
        phenotype_source=config.source_population.column or config.target_population.column,
        source_population=config.source_population.label,
        target_population=config.target_population.label,
        sample_ids=config.sample_ids,
        self_exclusion=effective_self_exclusion,
    )
    parameters.update(
        {
            "distance_metric": "euclidean",
            "distance_formula": "sqrt(sum((source-target)^2))",
            "spatial_index": "scipy.spatial.cKDTree",
            "zero_distance_exclusion": (
                "all zero-distance targets when the source row belongs to target (CytoMAP 1.4.22 behavior)"
                if cytomap_zero_exclusion
                else "identical source row only"
            ),
            "output_rows": len(result_table),
            "marker_size": float(config.marker_size), "distance_display_xscale": "log" if config.log_x else "linear",
            "display_clipping_1_99": config.display_clipping,
            "visualization_style": "trspa_nearest_v2", "primary_figures": ["nearest_connections", "nearest_density"],
            "nearest_pair_identity": "preserved Sample/row keys and spatial-index target positions; not a CellID join",
            "display_max_edges_per_sample": 10000, "display_max_points_per_sample": 100000, "display_seed": 42,
            "display_endpoint_policy": "background-point budget plus all displayed edge endpoints in their original CellType colours",
            "density_method": "Gaussian KDE; Scott bandwidth; g(x)=f(x)+f(-x) on x>=0",
            "density_grid_points": 512, "density_upper_tail_bandwidths": 4,
            "density_normalization": "unit mass over [0,max+4h] using exact reflected kernel integral",
            "density_fallback": "N<3 or constant: discrete empirical probability mass; unstable KDE: normalized histogram",
            "log_display_nonpositive_policy": (
                "zero x not shown; raw values retained; KDE uses all nonnegative distances; no log-variable KDE"
            ),
            "roi_policy": "existing point selection unchanged; optional unambiguous Tissue outline is context only",
        }
    )
    if progress:
        progress(100, "Nearest-neighbor analysis complete")
    outline = None
    if isinstance(data, SpatialDataset) and len(data.sample_values()) == 1:
        tissue = data.get_region("tissue")
        if tissue is not None and tissue.geometry.is_valid and not tissue.geometry.is_empty:
            outline = tissue.geometry
    return NearestNeighborResult(
        result_table, describe_values(result_table["nearest_distance"], "nearest_distance"), parameters, warnings,
        pd.concat(pairs, ignore_index=True), pd.concat(context, ignore_index=True), pd.DataFrame(summaries), outline,
    )
