"""Cell-level fixed-radius neighborhood enrichment inside ECM or Stroma."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
import shapely

from spatial_protein_app import __version__
from spatial_protein_app.analysis.neighborhood import NeighborhoodConfig, run_neighborhood
from spatial_protein_app.analysis.populations import PopulationDefinition
from spatial_protein_app.analysis.proximity_common import ProgressCallback
from spatial_protein_app.analysis.region_domain import enrichment_region
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.spatial_colocalization_results import SpatialColocalizationIndexResult


@dataclass(frozen=True, slots=True)
class SpatialColocalizationIndexConfig:
    """Region, population source, selected types, and fixed XY radius."""

    population_column: str
    selected_populations: tuple[Any, ...]
    radius_um: float = 50.0
    analysis_region_role: str = "ecm"
    sample_id: str | None = None
    tumor_expansion_um: float = 300.0


def run_spatial_colocalization_index(
    dataset: SpatialDataset,
    config: SpatialColocalizationIndexConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> SpatialColocalizationIndexResult:
    """Calculate directional neighborhood enrichment among cells covered by a region."""

    region, region_parameters, region_warnings = enrichment_region(
        dataset, config.analysis_region_role, config.tumor_expansion_um,
    )
    if config.population_column not in dataset.frame.columns:
        raise ValueError(f"Population column does not exist: {config.population_column}")
    if not config.selected_populations:
        raise ValueError("Select at least one cell population.")
    if not np.isfinite(config.radius_um) or config.radius_um <= 0:
        raise ValueError("Neighborhood radius must be a positive finite number.")
    if dataset.coordinate_unit.casefold() not in {"µm", "μm", "um"}:
        raise ValueError("Spatial Colocalization Index requires coordinates in µm.")
    _raise_if_cancelled(cancel_event)

    total_dataset_cells = len(dataset.frame)
    frame = dataset.frame
    sample_column = dataset.field_mapping.get("sample_id")
    if config.sample_id is not None and sample_column in frame.columns:
        frame = frame.loc[frame[sample_column].astype(str).eq(config.sample_id)]
    sample_cells = len(frame)
    numeric = frame[[dataset.x_column, dataset.y_column]].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
    frame = frame.loc[finite].copy()
    numeric = numeric.loc[finite]
    x = numeric[dataset.x_column].to_numpy(dtype=np.float64)
    y = numeric[dataset.y_column].to_numpy(dtype=np.float64)
    in_region = np.asarray(shapely.intersects_xy(region, x, y), dtype=bool)
    if config.analysis_region_role == "tumor_buffer":
        tumor = dataset.get_region("tumor")
        assert tumor is not None
        in_region &= ~np.asarray(shapely.intersects_xy(tumor.geometry, x, y), dtype=bool)
    region_frame = frame.loc[in_region].copy().reset_index(drop=False).rename(columns={"index": "_source_index"})
    if region_frame.empty:
        raise ValueError("No finite-coordinate cells are covered by the selected analysis region.")
    region_frame["_spatial_colocalization_row_id"] = np.arange(len(region_frame), dtype=np.int64)
    original_cell_id_column = dataset.field_mapping.get("cell_id")
    original_cell_ids = (
        region_frame[original_cell_id_column].copy()
        if original_cell_id_column in region_frame.columns
        else region_frame["_source_index"].copy()
    )
    subset_mapping = dict(dataset.field_mapping)
    subset_mapping["cell_id"] = "_spatial_colocalization_row_id"
    subset = replace(dataset, frame=region_frame, field_mapping=subset_mapping)
    populations = tuple(PopulationDefinition(config.population_column, value) for value in config.selected_populations)
    if progress:
        progress(8, f"Retained {len(region_frame):,} cells covered by {config.analysis_region_role}")

    def neighborhood_progress(value: int, message: str) -> None:
        if progress:
            progress(10 + int(value * 0.65), message)

    neighborhood = run_neighborhood(
        subset,
        NeighborhoodConfig(
            center_mode="cell",
            populations=populations,
            radius=config.radius_um,
            dimensions="2d",
            include_boundary=True,
            exclude_self=True,
        ),
        cancel_event=cancel_event,
        progress=neighborhood_progress,
    )
    _raise_if_cancelled(cancel_event)
    table = neighborhood.table.copy()
    source_lookup = region_frame.set_index("_spatial_colocalization_row_id")
    center_ids = pd.to_numeric(table["center_cell_id"], errors="raise").astype(np.int64)
    table.insert(2, "CellID", original_cell_ids.iloc[center_ids.to_numpy()].to_numpy())
    table.insert(3, "CellType", source_lookup.loc[center_ids, config.population_column].astype(str).to_numpy())
    table.rename(
        columns={"center_x": "X_um", "center_y": "Y_um", "n_cells": "TotalNeighborCount"},
        inplace=True,
    )
    keep_columns = ["CellID", "CellType", "X_um", "Y_um", "TotalNeighborCount"]
    target_count_columns: dict[str, str] = {}
    for population in populations:
        count_column = neighborhood.population_columns[population.label]["count"]
        display_column = f"{population.value} neighbor count"
        table.rename(columns={count_column: display_column}, inplace=True)
        target_count_columns[str(population.value)] = display_column
        keep_columns.append(display_column)
    per_cell = table.loc[:, keep_columns].copy()

    n_region = len(per_cell)
    selected_labels = [str(value) for value in config.selected_populations]
    region_counts = {
        label: int(region_frame[config.population_column].eq(value).sum())
        for label, value in zip(selected_labels, config.selected_populations, strict=True)
    }
    pair_rows: list[dict[str, Any]] = []
    matrix = pd.DataFrame(np.nan, index=selected_labels, columns=selected_labels, dtype=float)
    for source_label in selected_labels:
        source_rows = per_cell.loc[per_cell["CellType"].eq(source_label)]
        source_count = len(source_rows)
        valid_rows = source_rows.loc[source_rows["TotalNeighborCount"] > 0]
        valid_source_count = len(valid_rows)
        no_neighbor_count = source_count - valid_source_count
        for target_label in selected_labels:
            target_count = region_counts[target_label]
            target_column = target_count_columns[target_label]
            target_neighbors = valid_rows[target_column].to_numpy(dtype=np.float64)
            all_neighbors = valid_rows["TotalNeighborCount"].to_numpy(dtype=np.float64)
            observed = float(np.mean(target_neighbors / all_neighbors)) if valid_source_count else np.nan
            expected_numerator = target_count - 1 if source_label == target_label else target_count
            expected = expected_numerator / (n_region - 1) if n_region > 1 and expected_numerator >= 0 else np.nan
            enrichment = observed / expected if np.isfinite(observed) and np.isfinite(expected) and expected > 0 else np.nan
            matrix.loc[source_label, target_label] = enrichment
            sources_with_target = int((source_rows[target_column] > 0).sum())
            pair_rows.append(
                {
                    "Source type": source_label,
                    "Target type": target_label,
                    "Source cells": source_count,
                    "Target cells": target_count,
                    "Valid source cells": valid_source_count,
                    "Source cells with no neighbors": no_neighbor_count,
                    "Total target-neighbor count": int(source_rows[target_column].sum()),
                    "Mean target neighbors/source": float(target_neighbors.mean()) if valid_source_count else np.nan,
                    "Source cells with target neighbor": sources_with_target,
                    "Source with target neighbor (%)": sources_with_target / source_count * 100.0 if source_count else np.nan,
                    "Observed local fraction": observed,
                    "Expected region fraction": expected,
                    "Enrichment index": enrichment,
                }
            )
    pair_statistics = pd.DataFrame(pair_rows)
    finite_pairs = pair_statistics.loc[np.isfinite(pair_statistics["Enrichment index"])].copy()
    top = finite_pairs.nlargest(5, "Enrichment index")
    bottom = finite_pairs.nsmallest(5, "Enrichment index")
    summary = pd.concat([top.assign(Category="Top enriched"), bottom.assign(Category="Most depleted")], ignore_index=True)
    summary = summary.loc[:, ["Category", "Source type", "Target type", "Enrichment index"]]
    spatial_metadata = dataset.metadata.get("spatial_metadata", {})
    y_axis_direction = spatial_metadata.get("y_axis_direction") if isinstance(spatial_metadata, dict) else None
    parameters: dict[str, Any] = {
        "analysis": "spatial_colocalization_index",
        "definition": "cell_level_neighborhood_enrichment",
        "sample": config.sample_id,
        "analysis_region_role": config.analysis_region_role,
        **region_parameters,
        "region_area_um2": float(region.area),
        "population_column": config.population_column,
        "selected_populations": selected_labels,
        "neighborhood_radius_um": config.radius_um,
        "distance_metric": "euclidean_xy",
        "boundary_condition": "distance <= radius",
        "self_exclusion": True,
        "observed_definition": "mean over valid A source cells of n_i_B / n_i_all; n_i_all counts all region cells except self",
        "expected_definition": "N_B/(N-1) for A!=B; (N_A-1)/(N-1) for A==B",
        "enrichment_formula": "Observed(A->B) / Expected(B|A)",
        "no_valid_neighbor_policy": "exclude source from observed mean and record separately",
        "voronoi_map": "visualization_only",
        "pearson_used": False,
        "coordinate_units": dataset.coordinate_unit,
        "y_axis_direction": y_axis_direction,
        "total_dataset_cells": total_dataset_cells,
        "selected_sample_cells": sample_cells,
        "total_region_cells": n_region,
        "population_region_counts": region_counts,
        "spatial_index": neighborhood.parameters.get("spatial_index"),
        "software_version": __version__,
        "created_at": datetime.now(UTC).isoformat(),
    }
    if progress:
        progress(100, "Spatial Colocalization Index complete")
    warnings = region_warnings + neighborhood.warnings
    return SpatialColocalizationIndexResult(matrix, pair_statistics, per_cell, summary, parameters, warnings)


def _raise_if_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Spatial Colocalization Index was cancelled.")
