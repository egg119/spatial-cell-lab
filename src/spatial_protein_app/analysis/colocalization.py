"""Directional cell colocalization with explicit, non-causal spatial metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from spatial_protein_app.analysis.common import SpatialInput
from spatial_protein_app.analysis.local_density import LocalDensityConfig, run_local_density
from spatial_protein_app.analysis.nearest_neighbor import NearestNeighborConfig, run_nearest_neighbor
from spatial_protein_app.analysis.neighborhood import NeighborhoodConfig, run_neighborhood
from spatial_protein_app.analysis.populations import PopulationDefinition, population_mask
from spatial_protein_app.analysis.proximity_common import (
    CoordinateDimensions,
    ProgressCallback,
    base_parameters,
    coordinate_matrix,
    prepare_working_frame,
)
from spatial_protein_app.models.colocalization_results import (
    ColocalizationResult,
    NeighborhoodCorrelationMatrixResult,
    PearsonCorrelationResult,
)


@dataclass(frozen=True, slots=True)
class ColocalizationConfig:
    """Populations, radius, dimensions, and grid used by all reported metrics."""

    population_a: PopulationDefinition
    population_b: PopulationDefinition
    radius: float
    sample_ids: list[str] | None = None
    dimensions: CoordinateDimensions = "2d"
    grid_spacing: float | None = None
    include_boundary: bool = True
    exclude_self: bool = True


def compute_neighborhood_pearson(
    first: pd.Series | Sequence[float],
    second: pd.Series | Sequence[float],
    *,
    n_cells: pd.Series | Sequence[float],
) -> PearsonCorrelationResult:
    """Calculate pairwise-complete Pearson correlation only where n_cells > 0."""

    first_numeric = pd.to_numeric(pd.Series(first, copy=False), errors="coerce").to_numpy(dtype=np.float64)
    second_numeric = pd.to_numeric(pd.Series(second, copy=False), errors="coerce").to_numpy(dtype=np.float64)
    totals = pd.to_numeric(pd.Series(n_cells, copy=False), errors="coerce").to_numpy(dtype=np.float64)
    if len(first_numeric) != len(second_numeric) or len(first_numeric) != len(totals):
        raise ValueError("Neighborhood count vectors must have the same length.")
    finite = (totals > 0) & np.isfinite(first_numeric) & np.isfinite(second_numeric)
    x = first_numeric[finite]
    y = second_numeric[finite]
    n_neighborhoods = int(finite.sum())
    if n_neighborhoods < 2:
        return PearsonCorrelationResult(
            np.nan,
            np.nan,
            n_neighborhoods,
            "Pearson correlation requires at least two neighborhoods with finite paired counts.",
        )
    constant_names: list[str] = []
    if np.ptp(x) == 0:
        constant_names.append("first population")
    if np.ptp(y) == 0:
        constant_names.append("second population")
    if constant_names:
        return PearsonCorrelationResult(
            np.nan,
            np.nan,
            n_neighborhoods,
            f"Pearson correlation is undefined because {' and '.join(constant_names)} count vector is constant.",
        )
    statistic = pearsonr(x, y)
    coefficient = float(statistic.statistic)
    p_value = float(statistic.pvalue)
    if not np.isfinite(coefficient) or not np.isfinite(p_value):
        return PearsonCorrelationResult(
            np.nan,
            np.nan,
            n_neighborhoods,
            "Pearson correlation was numerically undefined for the selected neighborhoods.",
        )
    return PearsonCorrelationResult(coefficient, p_value, n_neighborhoods)


def compute_population_correlation_matrix(
    neighborhoods: pd.DataFrame,
    population_count_columns: Mapping[str, str],
    *,
    parameters: Mapping[str, Any] | None = None,
) -> NeighborhoodCorrelationMatrixResult:
    """Return population-by-population Pearson results from grid-neighborhood counts."""

    if not population_count_columns:
        raise ValueError("Select at least one population count column for the correlation matrix.")
    missing = [column for column in ["n_cells", *population_count_columns.values()] if column not in neighborhoods.columns]
    if missing:
        raise ValueError(f"Neighborhood count columns do not exist: {', '.join(missing)}")
    labels = list(population_count_columns)
    correlations = pd.DataFrame(np.nan, index=labels, columns=labels, dtype=np.float64)
    p_values = pd.DataFrame(np.nan, index=labels, columns=labels, dtype=np.float64)
    n_values = pd.DataFrame(0, index=labels, columns=labels, dtype=np.int64)
    explanations = pd.DataFrame(None, index=labels, columns=labels, dtype=object)
    for row_position, row_label in enumerate(labels):
        row_values = neighborhoods[population_count_columns[row_label]]
        for column_label in labels[row_position:]:
            result = compute_neighborhood_pearson(
                row_values, neighborhoods[population_count_columns[column_label]], n_cells=neighborhoods["n_cells"]
            )
            for left, right in ((row_label, column_label), (column_label, row_label)):
                correlations.loc[left, right] = result.coefficient
                p_values.loc[left, right] = result.p_value
                n_values.loc[left, right] = result.n_neighborhoods
                explanations.loc[left, right] = result.explanation
    snapshot = dict(parameters or {})
    snapshot.update(
        {
            "analysis": "neighborhood_correlation_matrix",
            "correlation_method": "pearson",
            "population_count_columns": dict(population_count_columns),
            "n_neighborhood_rows": int(pd.to_numeric(neighborhoods["n_cells"], errors="coerce").gt(0).sum()),
            "correlation_input": "non-empty grid-centered population counts",
            "empty_neighborhood_policy": "exclude n_cells == 0",
            "missing_value_policy": "pairwise complete finite counts",
        }
    )
    return NeighborhoodCorrelationMatrixResult(correlations, p_values, n_values, explanations, snapshot)


def run_colocalization(
    data: SpatialInput,
    config: ColocalizationConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> ColocalizationResult:
    """Compute directional nearest, radius-neighbor, and grid-correlation metrics."""

    if not np.isfinite(config.radius) or config.radius <= 0:
        raise ValueError("Colocalization radius must be a positive finite number.")
    grid_spacing = config.grid_spacing if config.grid_spacing is not None else config.radius / 2.0
    if not np.isfinite(grid_spacing) or grid_spacing <= 0:
        raise ValueError("Grid spacing must be a positive finite number.")
    frame, mapping = prepare_working_frame(data, config.sample_ids)
    phenotype_sources = {config.population_a.column, config.population_b.column} - {None}
    if len(phenotype_sources) > 1:
        raise ValueError("Population A and Population B must use the same phenotype source column.")
    include_boundary = config.include_boundary
    coordinates, valid_coordinates, _, coordinate_warning = coordinate_matrix(
        frame, mapping, config.dimensions, "normal"
    )
    del coordinates
    a_selected = population_mask(frame, config.population_a).to_numpy(dtype=bool) & valid_coordinates
    b_selected = population_mask(frame, config.population_b).to_numpy(dtype=bool) & valid_coordinates
    if not a_selected.any():
        raise ValueError("Population A contains no cells with valid coordinates in the selected samples.")
    if not b_selected.any():
        raise ValueError("Population B contains no cells with valid coordinates in the selected samples.")
    sample_column = mapping["sample_id"]
    selected_samples = frame[sample_column].dropna().astype(str).unique().tolist()
    parameters = base_parameters(
        data,
        mapping,
        analysis="colocalization",
        mode="normal",
        dimensions=config.dimensions,
        phenotype_source=config.population_a.column or config.population_b.column,
        source_population=config.population_a.label,
        target_population=config.population_b.label,
        sample_ids=selected_samples,
        self_exclusion=config.exclude_self,
    )
    parameters.update(
        {
            "population_a": config.population_a.label,
            "population_b": config.population_b.label,
            "coordinate_dimensions": config.dimensions,
            "radius": config.radius,
            "grid_spacing": grid_spacing,
            "grid_step": grid_spacing,
            "neighborhood_geometry": "circle" if config.dimensions == "2d" else "sphere",
            "boundary_condition": "distance <= radius" if include_boundary else "distance < radius",
            "correlation_method": "pearson",
            "correlation_alternative": "two-sided",
            "correlation_input": "non-empty grid-centered population counts",
            "empty_neighborhood_policy": "exclude n_cells == 0",
            "distance_metric": "euclidean",
            "spatial_index": "scipy.spatial.cKDTree",
            "neighbor_fraction_definition": "fraction of source cells with target neighbor_count > 0",
            "causal_interpretation": "not supported; metrics describe spatial association only",
        }
    )
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_result(parameters)

    nearest_a_to_b = run_nearest_neighbor(
        data,
        NearestNeighborConfig(
            config.population_a,
            config.population_b,
            sample_ids=config.sample_ids,
            dimensions=config.dimensions,
            mode="normal",
            exclude_self=config.exclude_self,
        ),
        cancel_event=cancel_event,
        progress=_stage_progress(progress, 0, 18, "A → B nearest: "),
    )
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_result(parameters)
    nearest_b_to_a = run_nearest_neighbor(
        data,
        NearestNeighborConfig(
            config.population_b,
            config.population_a,
            sample_ids=config.sample_ids,
            dimensions=config.dimensions,
            mode="normal",
            exclude_self=config.exclude_self,
        ),
        cancel_event=cancel_event,
        progress=_stage_progress(progress, 18, 36, "B → A nearest: "),
    )
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_result(parameters)
    neighbors_a_to_b_result = run_local_density(
        data,
        LocalDensityConfig(
            config.population_a,
            config.population_b,
            config.radius,
            sample_ids=config.sample_ids,
            dimensions=config.dimensions,
            mode="normal",
            include_boundary=include_boundary,
            exclude_self=config.exclude_self,
        ),
        cancel_event=cancel_event,
        progress=_stage_progress(progress, 36, 54, "B around A: "),
    )
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_result(parameters)
    neighbors_b_to_a_result = run_local_density(
        data,
        LocalDensityConfig(
            config.population_b,
            config.population_a,
            config.radius,
            sample_ids=config.sample_ids,
            dimensions=config.dimensions,
            mode="normal",
            include_boundary=include_boundary,
            exclude_self=config.exclude_self,
        ),
        cancel_event=cancel_event,
        progress=_stage_progress(progress, 54, 72, "A around B: "),
    )
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_result(parameters)
    populations = (
        (config.population_a,)
        if config.population_a == config.population_b
        else (config.population_a, config.population_b)
    )
    neighborhoods = run_neighborhood(
        data,
        NeighborhoodConfig(
            center_mode="grid",
            populations=populations,
            radius=config.radius,
            sample_ids=config.sample_ids,
            dimensions=config.dimensions,
            grid_spacing=grid_spacing,
            include_boundary=include_boundary,
            exclude_self=False,
        ),
        cancel_event=cancel_event,
        progress=_stage_progress(progress, 72, 96, "Grid neighborhoods: "),
    )
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_result(parameters)

    a_count_column = neighborhoods.population_columns[config.population_a.label]["count"]
    b_count_column = neighborhoods.population_columns[config.population_b.label]["count"]
    correlation = compute_neighborhood_pearson(
        neighborhoods.table[a_count_column],
        neighborhoods.table[b_count_column],
        n_cells=neighborhoods.table["n_cells"],
    )
    neighbors_a_to_b = _neighbor_table(neighbors_a_to_b_result.table, "A → B")
    neighbors_b_to_a = _neighbor_table(neighbors_b_to_a_result.table, "B → A")
    overview = _build_overview(
        config,
        nearest_a_to_b.table,
        nearest_b_to_a.table,
        neighbors_a_to_b,
        neighbors_b_to_a,
        correlation,
    )
    parameters.update(
        {
            "population_a_valid_cells": int(a_selected.sum()),
            "population_b_valid_cells": int(b_selected.sum()),
            "n_grid_neighborhoods": correlation.n_neighborhoods,
            "population_a_grid_count_column": a_count_column,
            "population_b_grid_count_column": b_count_column,
            "missing_value_policy": "pairwise complete finite neighborhood counts",
            "visualization_style": "cytomap_compatible",
            "correlation_colormap": "cytomap_redblue",
            "correlation_color_vmin": -1.0,
            "correlation_color_vmax": 1.0,
        }
    )
    warnings = _unique_warnings(
        [coordinate_warning] if coordinate_warning else [],
        nearest_a_to_b.warnings,
        nearest_b_to_a.warnings,
        neighbors_a_to_b_result.warnings,
        neighbors_b_to_a_result.warnings,
        neighborhoods.warnings,
        [correlation.explanation] if correlation.explanation else [],
    )
    if progress:
        progress(100, "Colocalization analysis complete")
    return ColocalizationResult(
        overview,
        nearest_a_to_b.table,
        nearest_b_to_a.table,
        neighbors_a_to_b,
        neighbors_b_to_a,
        neighborhoods.table,
        correlation,
        parameters,
        warnings,
    )


def _neighbor_table(table: pd.DataFrame, direction: str) -> pd.DataFrame:
    output = table.copy()
    output = output.rename(columns={"local_count": "neighbor_count"})
    output.insert(0, "direction", direction)
    output["has_neighbor"] = output["neighbor_count"].gt(0)
    return output


def _build_overview(
    config: ColocalizationConfig,
    nearest_a_to_b: pd.DataFrame,
    nearest_b_to_a: pd.DataFrame,
    neighbors_a_to_b: pd.DataFrame,
    neighbors_b_to_a: pd.DataFrame,
    correlation: PearsonCorrelationResult,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "population_a": config.population_a.label,
                "population_b": config.population_b.label,
                "radius": config.radius,
                "n_a_cells": len(nearest_a_to_b),
                "n_b_cells": len(nearest_b_to_a),
                "median_a_to_b_nearest_distance": _finite_median(nearest_a_to_b["nearest_distance"]),
                "median_b_to_a_nearest_distance": _finite_median(nearest_b_to_a["nearest_distance"]),
                "fraction_a_with_b_neighbor": float(neighbors_a_to_b["has_neighbor"].mean()),
                "fraction_b_with_a_neighbor": float(neighbors_b_to_a["has_neighbor"].mean()),
                "mean_b_neighbors_around_a": float(neighbors_a_to_b["neighbor_count"].mean()),
                "median_b_neighbors_around_a": float(neighbors_a_to_b["neighbor_count"].median()),
                "mean_a_neighbors_around_b": float(neighbors_b_to_a["neighbor_count"].mean()),
                "median_a_neighbors_around_b": float(neighbors_b_to_a["neighbor_count"].median()),
                "neighborhood_pearson_r": correlation.coefficient,
                "neighborhood_pearson_p_value": correlation.p_value,
                "n_grid_neighborhoods": correlation.n_neighborhoods,
                "correlation_explanation": correlation.explanation,
            }
        ]
    )


def _finite_median(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    finite = numeric[np.isfinite(numeric)]
    return float(np.median(finite)) if len(finite) else np.nan


def _stage_progress(
    progress: ProgressCallback | None,
    start: int,
    end: int,
    prefix: str,
) -> ProgressCallback | None:
    if progress is None:
        return None

    def report(percent: int, message: str) -> None:
        progress(start + int((end - start) * max(0, min(100, percent)) / 100), f"{prefix}{message}")

    return report


def _unique_warnings(*groups: Sequence[str]) -> list[str]:
    warnings: list[str] = []
    for group in groups:
        for warning in group:
            if warning not in warnings:
                warnings.append(warning)
    return warnings


def _cancelled_result(parameters: dict[str, Any]) -> ColocalizationResult:
    explanation = "Colocalization analysis was cancelled; no partial result should be stored."
    return ColocalizationResult(
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        PearsonCorrelationResult(np.nan, np.nan, 0, explanation),
        parameters,
        [explanation],
    )
