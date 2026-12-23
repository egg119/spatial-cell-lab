"""Formal cell-density analysis and raw XY grid construction for Phase 2B."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from threading import Event
from typing import Literal

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from spatial_protein_app.analysis.common import SpatialInput
from spatial_protein_app.analysis.local_density import LocalDensityConfig, run_local_density
from spatial_protein_app.analysis.populations import PopulationDefinition, population_mask
from spatial_protein_app.analysis.proximity_common import (
    CoordinateDimensions,
    ProgressCallback,
    coordinate_matrix,
    describe_values,
    prepare_working_frame,
)
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.density_results import (
    CellDensityResult,
    DensityDisplayGrid,
    DensityGrid,
    DensityGridValue,
)

GridSize = float | Literal["auto"]


@dataclass(frozen=True, slots=True)
class CellDensityConfig:
    """Parameters for cell-centered density values and an XY density grid."""

    source_population: PopulationDefinition
    target_population: PopulationDefinition
    radius: float
    sample_ids: list[str] | None = None
    dimensions: CoordinateDimensions = "2d"
    grid_bin_size: GridSize = "auto"
    include_boundary: bool = True
    exclude_self: bool = True


def run_cell_density(
    data: SpatialInput,
    config: CellDensityConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> CellDensityResult:
    """Calculate local counts/densities and raw target-population XY grid maps.

    Cell-centered radius queries delegate to the already validated Phase 2A
    ``run_local_density`` implementation. Grid values are an independent XY
    bin aggregation and are never Gaussian-smoothed in this function.
    """

    _validate_config(config)
    if cancel_event is not None and cancel_event.is_set():
        return _empty_cancelled_result(config)
    if progress:
        progress(2, "Calculating cell-centered density")
    local_result = run_local_density(
        data,
        LocalDensityConfig(
            source_population=config.source_population,
            target_population=config.target_population,
            radius=config.radius,
            sample_ids=config.sample_ids,
            dimensions=config.dimensions,
            mode="normal",
            include_boundary=config.include_boundary,
            exclude_self=config.exclude_self,
        ),
        cancel_event=cancel_event,
        progress=_scaled_progress(progress, 2, 58),
    )
    coordinate_unit = data.coordinate_unit if isinstance(data, SpatialDataset) else "unknown"
    counts = local_result.table["local_count"].to_numpy(dtype=np.int64)
    density, density_unit = density_from_counts(counts, config.radius, config.dimensions, coordinate_unit)
    cell_table = local_result.table.copy()
    cell_table["density"] = density
    cell_table["density_unit"] = density_unit

    grids: dict[str, DensityGrid] = {}
    if cancel_event is None or not cancel_event.is_set():
        if progress:
            progress(62, "Building raw density grid")
        grids = aggregate_density_grids(
            data,
            config,
            cancel_event=cancel_event,
            progress=_scaled_progress(progress, 62, 96),
        )

    count_statistics = describe_values(cell_table["local_count"], "local_count")
    density_statistics = describe_values(cell_table["density"], "density")
    density_statistics.insert(1, "unit", density_unit)
    count_statistics.insert(1, "unit", "cells")
    statistics = pd.concat((count_statistics, density_statistics), ignore_index=True)
    parameters = dict(local_result.parameters)
    parameters.update(
        {
            "analysis": "cell_density",
            "analysis_mode": "normal",
            "coordinate_unit": coordinate_unit,
            "density_unit": density_unit,
            "grid_dimension": "XY",
            "requested_grid_bin_size": config.grid_bin_size,
            "resolved_grid_bin_sizes": {sample: grid.bin_size for sample, grid in grids.items()},
            "grid_density_units": {sample: grid.density_unit for sample, grid in grids.items()},
            "grid_raw_values": ["cell_count", "density"],
            "smoothing_applied_to_raw_data": False,
        }
    )
    if progress:
        progress(100, "Cell-density analysis complete")
    return CellDensityResult(cell_table, statistics, grids, parameters, list(local_result.warnings))


def aggregate_density_grids(
    data: SpatialInput,
    config: CellDensityConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, DensityGrid]:
    """Aggregate target cells into per-sample raw XY count and density grids."""

    _validate_config(config)
    frame, mapping = prepare_working_frame(data, config.sample_ids)
    sample_column = mapping["sample_id"]
    coordinate_unit = data.coordinate_unit if isinstance(data, SpatialDataset) else "unknown"
    sample_names = frame[sample_column].dropna().astype(str).unique().tolist()
    grids: dict[str, DensityGrid] = {}
    for sample_number, sample_name in enumerate(sample_names, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break
        sample = frame.loc[frame[sample_column].astype(str).eq(sample_name)].copy()
        coordinates, valid_coordinates, _, _ = coordinate_matrix(sample, mapping, "2d", "normal")
        selected = population_mask(sample, config.target_population).to_numpy(dtype=bool) & valid_coordinates
        target_coordinates = coordinates[selected]
        if not len(target_coordinates):
            raise ValueError(f"Sample {sample_name} contains no valid target cells for a density grid.")
        bin_size = _resolved_bin_size(config.grid_bin_size, config.radius)
        x_edges = _edges_from_size(target_coordinates[:, 0], bin_size)
        y_edges = _edges_from_size(target_coordinates[:, 1], bin_size)
        counts, _, _ = np.histogram2d(target_coordinates[:, 1], target_coordinates[:, 0], bins=(y_edges, x_edges))
        count_values = counts.astype(np.int64, copy=False)
        density_values, density_unit = grid_density_from_counts(count_values, bin_size, coordinate_unit)
        table = _density_grid_table(sample_name, count_values, density_values, x_edges, y_edges, density_unit)
        grids[sample_name] = DensityGrid(
            sample_id=sample_name,
            count_values=count_values,
            density_values=density_values,
            x_edges=x_edges,
            y_edges=y_edges,
            table=table,
            bin_size=bin_size,
            density_unit=density_unit,
        )
        if progress:
            progress(int(100 * sample_number / max(1, len(sample_names))), f"Built grid for {sample_name}")
    return grids


def smooth_density_grid(
    grid: DensityGrid,
    *,
    value_mode: DensityGridValue = "density",
    sigma: float = 0.0,
) -> DensityDisplayGrid:
    """Return a display-only Gaussian-smoothed grid without mutating raw values."""

    if value_mode not in {"local_count", "density"}:
        raise ValueError("value_mode must be 'local_count' or 'density'.")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Gaussian sigma must be a finite value greater than or equal to zero.")
    raw = grid.count_values.astype(np.float64) if value_mode == "local_count" else grid.density_values.astype(np.float64)
    values = raw.copy() if sigma == 0 else _nan_aware_gaussian(raw, sigma)
    return DensityDisplayGrid(
        values=values,
        raw_values=raw.copy(),
        value_mode=value_mode,
        gaussian_sigma=float(sigma),
        parameters={
            "sample_id": grid.sample_id,
            "value_mode": value_mode,
            "gaussian_sigma": float(sigma),
            "display_only_smoothing": sigma > 0,
            "raw_grid_unchanged": True,
        },
    )


def density_from_counts(
    counts: np.ndarray,
    radius: float,
    dimensions: CoordinateDimensions,
    coordinate_unit: str,
) -> tuple[np.ndarray, str]:
    """Normalize radius counts by a circle/sphere and return an explicit unit."""

    count_values = np.asarray(counts, dtype=np.float64)
    volume = pi * radius**2 if dimensions == "2d" else (4.0 / 3.0) * pi * radius**3
    density = count_values / volume
    if _is_micrometre(coordinate_unit):
        scale = 1_000_000.0 if dimensions == "2d" else 1_000_000_000.0
        exponent = "²" if dimensions == "2d" else "³"
        return density * scale, f"cells/mm{exponent}"
    exponent = "²" if dimensions == "2d" else "³"
    return density, f"cells/coordinate-unit{exponent}"


def grid_density_from_counts(
    counts: np.ndarray,
    bin_size: float,
    coordinate_unit: str,
) -> tuple[np.ndarray, str]:
    """Normalize raw XY bin counts by square area with truthful units."""

    density = np.asarray(counts, dtype=np.float64) / bin_size**2
    if _is_micrometre(coordinate_unit):
        return density * 1_000_000.0, "cells/mm²"
    return density, "cells/coordinate-unit²"


def _validate_config(config: CellDensityConfig) -> None:
    if not np.isfinite(config.radius) or config.radius <= 0:
        raise ValueError("Radius must be a positive finite number.")
    if config.grid_bin_size != "auto" and (
        not np.isfinite(config.grid_bin_size) or config.grid_bin_size <= 0
    ):
        raise ValueError("Grid bin size must be 'auto' or a positive finite number.")


def _resolved_bin_size(value: GridSize, radius: float) -> float:
    return float(radius / 2.0 if value == "auto" else value)


def _edges_from_size(values: np.ndarray, bin_size: float) -> np.ndarray:
    lower = float(values.min())
    upper = float(values.max())
    bin_count = max(1, int(np.ceil((upper - lower) / bin_size)))
    return lower + np.arange(bin_count + 1, dtype=np.float64) * bin_size


def _density_grid_table(
    sample_id: str,
    counts: np.ndarray,
    density: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    density_unit: str,
) -> pd.DataFrame:
    y_index, x_index = np.indices(counts.shape)
    return pd.DataFrame(
        {
            "sample_id": sample_id,
            "x_bin": x_index.ravel(),
            "y_bin": y_index.ravel(),
            "x_min": x_edges[x_index.ravel()],
            "x_max": x_edges[x_index.ravel() + 1],
            "y_min": y_edges[y_index.ravel()],
            "y_max": y_edges[y_index.ravel() + 1],
            "cell_count": counts.ravel(),
            "density": density.ravel(),
            "density_unit": density_unit,
        }
    )


def _nan_aware_gaussian(values: np.ndarray, sigma: float) -> np.ndarray:
    finite = np.isfinite(values)
    numerator = gaussian_filter(np.where(finite, values, 0.0), sigma=sigma)
    denominator = gaussian_filter(finite.astype(np.float64), sigma=sigma)
    return np.asarray(
        np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan, dtype=np.float64),
            where=denominator > np.finfo(np.float64).eps,
        ),
        dtype=np.float64,
    )


def _is_micrometre(unit: str) -> bool:
    return unit.casefold() in {"µm", "μm", "um"}


def _scaled_progress(
    callback: ProgressCallback | None,
    lower: int,
    upper: int,
) -> ProgressCallback | None:
    if callback is None:
        return None

    def scaled(value: int, message: str) -> None:
        callback(int(lower + (upper - lower) * value / 100), message)

    return scaled


def _empty_cancelled_result(config: CellDensityConfig) -> CellDensityResult:
    """Return a type-stable value that the task runner will discard on cancellation."""

    table = pd.DataFrame(
        columns=[
            "sample_id",
            "cell_id",
            "x",
            "y",
            "z",
            "source_type",
            "target_population",
            "radius",
            "local_count",
            "density",
            "density_unit",
        ]
    )
    return CellDensityResult(
        table=table,
        statistics=pd.DataFrame(),
        grids={},
        parameters={
            "analysis": "cell_density",
            "cancelled": True,
            "radius": config.radius,
            "coordinate_dimensions": config.dimensions,
        },
    )
