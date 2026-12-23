"""Unified cKDTree neighborhood composition engine for Phase 2B analyses."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Event
from typing import Literal

import numpy as np
import pandas as pd

from spatial_protein_app import __version__
from spatial_protein_app.analysis.common import SpatialInput
from spatial_protein_app.analysis.populations import PopulationDefinition, population_mask
from spatial_protein_app.analysis.proximity_common import (
    CoordinateDimensions,
    ProgressCallback,
    cell_ids,
    coordinate_matrix,
    prepare_working_frame,
)
from spatial_protein_app.analysis.spatial_index import SpatialIndex
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.neighborhood_results import NeighborhoodResult

NeighborhoodCenter = Literal["cell", "grid"]


@dataclass(frozen=True, slots=True)
class NeighborhoodConfig:
    """Shared parameters for cell- or regular-grid-centered neighborhoods."""

    center_mode: NeighborhoodCenter
    populations: tuple[PopulationDefinition, ...]
    radius: float
    center_population: PopulationDefinition = PopulationDefinition()
    sample_ids: list[str] | None = None
    dimensions: CoordinateDimensions = "2d"
    grid_spacing: float | None = None
    include_boundary: bool = True
    exclude_self: bool = True
    max_grid_centers: int = 1_000_000


def run_neighborhood(
    data: SpatialInput,
    config: NeighborhoodConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> NeighborhoodResult:
    """Count one or more populations around cell or grid centers using cKDTree."""

    _validate_config(config)
    if cancel_event is not None and cancel_event.is_set():
        return _empty_cancelled_result(config)
    frame, mapping = prepare_working_frame(data, config.sample_ids)
    sample_column = mapping["sample_id"]
    sample_names = frame[sample_column].dropna().astype(str).unique().tolist()
    column_map = population_column_names(config.populations)
    tables: list[pd.DataFrame] = []
    warnings: list[str] = []
    total_centers = 0
    for sample_number, sample_name in enumerate(sample_names, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break
        sample = frame.loc[frame[sample_column].astype(str).eq(sample_name)].copy()
        coordinates, valid_coordinates, display_z, coordinate_warning = coordinate_matrix(
            sample, mapping, config.dimensions, "normal"
        )
        if coordinate_warning and coordinate_warning not in warnings:
            warnings.append(coordinate_warning)
        valid_sample = sample.loc[valid_coordinates].copy()
        valid_coordinates_only = coordinates[valid_coordinates]
        valid_z = display_z[valid_coordinates]
        if not len(valid_sample):
            warnings.append(f"Sample {sample_name} contains no finite coordinates and was skipped.")
            continue
        if config.center_mode == "cell":
            center_selected = population_mask(valid_sample, config.center_population).to_numpy(dtype=bool)
            if not center_selected.any():
                warnings.append(f"Sample {sample_name} contains no center cells and was skipped.")
                continue
            centers = valid_coordinates_only[center_selected]
            center_keys = valid_sample.loc[center_selected, "_spatial_row_key"].to_numpy(dtype=np.int64)
            center_ids = cell_ids(valid_sample.loc[center_selected], mapping)
            center_z = valid_z[center_selected]
            exclude_self = config.exclude_self
        else:
            spacing = config.grid_spacing if config.grid_spacing is not None else config.radius / 2.0
            centers = _regular_grid_centers(valid_coordinates_only, spacing, config.max_grid_centers)
            center_keys = np.full(len(centers), -1, dtype=np.int64)
            center_ids = np.full(len(centers), pd.NA, dtype=object)
            center_z = centers[:, 2] if config.dimensions == "3d" else np.full(len(centers), np.nan)
            exclude_self = False
        total_centers += len(centers)
        if total_centers > config.max_grid_centers and config.center_mode == "grid":
            raise ValueError(f"Requested grids exceed max_grid_centers={config.max_grid_centers:,} across samples.")

        all_index = SpatialIndex(
            valid_coordinates_only,
            valid_sample["_spatial_row_key"].to_numpy(dtype=np.int64),
        )
        n_cells = all_index.radius_count(
            centers,
            center_keys,
            config.radius,
            include_boundary=config.include_boundary,
            exclude_self=exclude_self,
        )
        output: dict[str, object] = {
            "neighborhood_id": [f"{sample_name}_{config.center_mode}_{index + 1:07d}" for index in range(len(centers))],
            "sample_id": sample_name,
            "center_cell_id": center_ids,
            "center_x": centers[:, 0],
            "center_y": centers[:, 1],
            "center_z": center_z,
            "radius": config.radius,
            "n_cells": n_cells,
        }
        for population_number, population in enumerate(config.populations, start=1):
            selected = population_mask(valid_sample, population).to_numpy(dtype=bool)
            target = valid_sample.loc[selected]
            target_index = SpatialIndex(
                valid_coordinates_only[selected],
                target["_spatial_row_key"].to_numpy(dtype=np.int64),
            )
            counts = target_index.radius_count(
                centers,
                center_keys,
                config.radius,
                include_boundary=config.include_boundary,
                exclude_self=exclude_self,
            )
            columns = column_map[population.label]
            output[columns["count"]] = counts
            output[columns["fraction"]] = np.divide(
                counts.astype(np.float64),
                n_cells,
                out=np.full(len(counts), np.nan, dtype=np.float64),
                where=n_cells != 0,
            )
            if progress:
                completed = (sample_number - 1) * max(1, len(config.populations)) + population_number
                total = len(sample_names) * max(1, len(config.populations))
                progress(int(5 + 90 * completed / total), f"Counted {population.label} around {sample_name}")
        tables.append(pd.DataFrame(output))
    if not tables and cancel_event is not None and cancel_event.is_set():
        return _empty_cancelled_result(config)
    if not tables:
        raise ValueError("No valid neighborhood centers were available for analysis.")
    result_table = pd.concat(tables, ignore_index=True)
    spacing_value = config.grid_spacing if config.grid_spacing is not None else config.radius / 2.0
    coordinate_unit = data.coordinate_unit if isinstance(data, SpatialDataset) else "unknown"
    parameters: dict[str, object] = {
        "analysis": "neighborhood_composition",
        "analysis_mode": "normal",
        "source_file": str(data.source_path) if isinstance(data, SpatialDataset) else None,
        "center_mode": config.center_mode,
        "center_population": config.center_population.label if config.center_mode == "cell" else None,
        "populations": [population.label for population in config.populations],
        "population_columns": column_map,
        "sample_ids": config.sample_ids or [],
        "coordinate_columns": {role: mapping.get(role) for role in ("x", "y", "z")},
        "coordinate_dimensions": config.dimensions,
        "coordinate_unit": coordinate_unit,
        "radius": config.radius,
        "grid_spacing": spacing_value if config.center_mode == "grid" else None,
        "boundary_condition": "distance <= radius" if config.include_boundary else "distance < radius",
        "self_exclusion": config.exclude_self if config.center_mode == "cell" else False,
        "spatial_index": "scipy.spatial.cKDTree via SpatialIndex",
        "dense_distance_matrix": False,
        "n_cells_definition": "all finite-coordinate cells within radius, after optional center-row self exclusion",
        "fraction_definition": "population_count / n_cells; NaN when n_cells = 0",
        "output_rows": len(result_table),
        "software_version": __version__,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    if progress:
        progress(100, "Neighborhood analysis complete")
    return NeighborhoodResult(result_table, parameters, column_map, warnings)


def population_column_names(
    populations: tuple[PopulationDefinition, ...],
) -> dict[str, dict[str, str]]:
    """Return deterministic, collision-free count/fraction columns by label."""

    result: dict[str, dict[str, str]] = {}
    used: set[str] = set()
    for population in populations:
        label = population.label
        if label in result:
            raise ValueError(f"Duplicate neighborhood population: {label}")
        stem = _safe_stem(label)
        unique_stem = stem
        suffix = 2
        while unique_stem.casefold() in used:
            unique_stem = f"{stem}_{suffix}"
            suffix += 1
        used.add(unique_stem.casefold())
        result[label] = {"count": f"{unique_stem}_count", "fraction": f"{unique_stem}_fraction"}
    return result


def regular_grid_centers(coordinates: np.ndarray, spacing: float, maximum: int = 1_000_000) -> np.ndarray:
    """Expose the existing grid convention for explicit region bounds or cell bounds."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Grid spacing must be a positive finite number.")
    if maximum <= 0:
        raise ValueError("Maximum grid centers must be positive.")
    return _regular_grid_centers(coordinates, spacing, maximum)


def _regular_grid_centers(coordinates: np.ndarray, spacing: float, maximum: int) -> np.ndarray:
    bounds = [
        (float(coordinates[:, dimension].min()), float(coordinates[:, dimension].max()))
        for dimension in range(coordinates.shape[1])
    ]
    axis_counts = [max(1, int(np.floor((upper - lower) / spacing + 1.0e-9)) + 1) for lower, upper in bounds]
    center_count = 1
    for count in axis_counts:
        center_count *= count
        if center_count > maximum:
            break
    if center_count > maximum:
        raise ValueError(
            f"Regular grid would create {center_count:,} centers, exceeding max_grid_centers={maximum:,}. "
            "Increase grid spacing."
        )
    axes = [lower + np.arange(count, dtype=np.float64) * spacing for (lower, _), count in zip(bounds, axis_counts, strict=True)]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([values.ravel() for values in mesh])


def _safe_stem(label: str) -> str:
    characters = [character if character.isalnum() else "_" for character in label.strip()]
    stem = "".join(characters).strip("_").lower()
    while "__" in stem:
        stem = stem.replace("__", "_")
    return stem or "population"


def _validate_config(config: NeighborhoodConfig) -> None:
    if config.center_mode not in {"cell", "grid"}:
        raise ValueError("center_mode must be 'cell' or 'grid'.")
    if not config.populations:
        raise ValueError("Select at least one population to count.")
    if not np.isfinite(config.radius) or config.radius <= 0:
        raise ValueError("Neighborhood radius must be a positive finite number.")
    if config.grid_spacing is not None and (not np.isfinite(config.grid_spacing) or config.grid_spacing <= 0):
        raise ValueError("Grid spacing must be a positive finite number.")
    if config.max_grid_centers <= 0:
        raise ValueError("max_grid_centers must be greater than zero.")


def _empty_cancelled_result(config: NeighborhoodConfig) -> NeighborhoodResult:
    """Return a type-stable value that the task runner will discard on cancellation."""

    column_map = population_column_names(config.populations)
    columns = [
        "neighborhood_id",
        "sample_id",
        "center_cell_id",
        "center_x",
        "center_y",
        "center_z",
        "radius",
        "n_cells",
    ]
    for population_columns in column_map.values():
        columns.extend((population_columns["count"], population_columns["fraction"]))
    return NeighborhoodResult(
        table=pd.DataFrame(columns=columns),
        parameters={
            "analysis": "neighborhood_composition",
            "cancelled": True,
            "center_mode": config.center_mode,
            "radius": config.radius,
            "coordinate_dimensions": config.dimensions,
        },
        population_columns=column_map,
    )
