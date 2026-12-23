"""Fixed-radius target-population counts and optional physical densities."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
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
from spatial_protein_app.models.spatial_results import LocalDensityResult


@dataclass(frozen=True, slots=True)
class LocalDensityConfig:
    """Explicit directed populations, radius, dimensions, and boundary behavior."""

    source_population: PopulationDefinition
    target_population: PopulationDefinition
    radius: float
    sample_ids: list[str] | None = None
    dimensions: CoordinateDimensions = "3d"
    mode: AnalysisMode = "cytomap_compatibility"
    include_boundary: bool = True
    exclude_self: bool = True


def run_local_density(
    data: SpatialInput,
    config: LocalDensityConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> LocalDensityResult:
    """Count target cells within radius for every source cell using an exact cKDTree."""

    if not np.isfinite(config.radius) or config.radius <= 0:
        raise ValueError("Radius must be a positive finite number.")
    frame, mapping = prepare_working_frame(data, config.sample_ids)
    phenotype_sources = {config.source_population.column, config.target_population.column} - {None}
    if len(phenotype_sources) > 1:
        raise ValueError("Source and target populations must use the same phenotype source column.")
    include_boundary = True if config.mode == "cytomap_compatibility" else config.include_boundary
    sample_column = mapping["sample_id"]
    sample_names = frame[sample_column].dropna().astype(str).unique().tolist()
    tables: list[pd.DataFrame] = []
    warnings: list[str] = []
    coordinate_unit = data.coordinate_unit if isinstance(data, SpatialDataset) else "unknown"
    cytomap_zero_exclusion = config.mode == "cytomap_compatibility"
    effective_self_exclusion = cytomap_zero_exclusion or config.exclude_self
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
        target = sample.loc[target_selected]
        source_keys = source["_spatial_row_key"].to_numpy(dtype=np.int64)
        target_keys = target["_spatial_row_key"].to_numpy(dtype=np.int64)
        index = SpatialIndex(coordinates[target_selected], target_keys)
        counts = index.radius_count(
            coordinates[source_selected],
            source_keys,
            config.radius,
            include_boundary=include_boundary,
            exclude_self=effective_self_exclusion,
            exclude_all_zero_when_query_is_target=cytomap_zero_exclusion,
        )
        density, density_unit = _physical_density(counts, config.radius, config.dimensions, coordinate_unit)
        x_column = mapping["x"]
        y_column = mapping["y"]
        table = pd.DataFrame(
            {
                "sample_id": sample_name,
                "cell_id": cell_ids(source, mapping),
                "x": pd.to_numeric(source[x_column], errors="coerce").to_numpy(dtype=np.float64),
                "y": pd.to_numeric(source[y_column], errors="coerce").to_numpy(dtype=np.float64),
                "z": display_z[source_selected],
                "source_type": config.source_population.label,
                "target_population": config.target_population.label,
                "radius": np.full(len(source), config.radius, dtype=np.float64),
                "local_count": counts,
                "density": density,
                "density_unit": density_unit,
            }
        )
        tables.append(table)
        if not len(target):
            warnings.append(f"Sample {sample_name} contains no valid target cells; counts are zero.")
    if not tables:
        raise ValueError("No valid source cells were available for local-density analysis.")
    result_table = pd.concat(tables, ignore_index=True)
    parameters = base_parameters(
        data,
        mapping,
        analysis="local_density",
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
            "radius": config.radius,
            "boundary_condition": "distance <= radius" if include_boundary else "distance < radius",
            "local_count_definition": "number of target cells inside the selected radius after optional self exclusion",
            "spatial_index": "scipy.spatial.cKDTree",
            "zero_distance_exclusion": (
                "all zero-distance targets when the source row belongs to target, before radius counting (CytoMAP 1.4.22 behavior)"
                if cytomap_zero_exclusion
                else "identical source row only"
            ),
            "density_unit": result_table["density_unit"].iloc[0],
            "output_rows": len(result_table),
        }
    )
    if progress:
        progress(100, "Local-density analysis complete")
    return LocalDensityResult(result_table, describe_values(result_table["local_count"], "local_count"), parameters, warnings)


def _physical_density(
    counts: np.ndarray,
    radius: float,
    dimensions: CoordinateDimensions,
    coordinate_unit: str,
) -> tuple[np.ndarray, str]:
    if coordinate_unit.casefold() not in {"µm", "μm", "um"}:
        return np.full(len(counts), np.nan, dtype=np.float64), "not calculated (coordinate unit is not µm)"
    if dimensions == "2d":
        return counts.astype(np.float64) / (pi * radius**2) * 1_000_000.0, "cells/mm²"
    return counts.astype(np.float64) / ((4.0 / 3.0) * pi * radius**3) * 1_000_000_000.0, "cells/mm³"
