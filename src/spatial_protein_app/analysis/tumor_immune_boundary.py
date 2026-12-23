"""Tumor-outward distance bands, ECM fractions, and immune infiltration statistics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
import shapely

from spatial_protein_app import __version__
from spatial_protein_app.analysis.proximity_common import ProgressCallback
from spatial_protein_app.analysis.region_domain import observation_domain
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.tumor_boundary_results import TumorImmuneBoundaryResult


@dataclass(frozen=True, slots=True)
class TumorImmuneBoundaryConfig:
    """Sample, immune populations, outward bands, and required region roles."""

    population_column: str
    selected_populations: tuple[Any, ...]
    distance_band_edges_um: tuple[float, ...] = (0.0, 50.0, 100.0, 200.0, 300.0)
    sample_id: str | None = None
    tumor_region_role: str = "tumor"
    ecm_region_role: str = "ecm"
    tissue_region_role: str = "tissue"


def validate_distance_band_edges(values: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    """Return finite, non-negative, strictly increasing distance edges."""

    edges = tuple(float(value) for value in values)
    if len(edges) < 2:
        raise ValueError("Distance bands require at least two edges.")
    numeric = np.asarray(edges, dtype=np.float64)
    if not np.isfinite(numeric).all() or np.any(numeric < 0):
        raise ValueError("Distance band edges must be finite and greater than or equal to zero.")
    if np.any(np.diff(numeric) <= 0):
        raise ValueError("Distance band edges must be strictly increasing.")
    return edges


def run_tumor_immune_boundary(
    dataset: SpatialDataset,
    config: TumorImmuneBoundaryConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> TumorImmuneBoundaryResult:
    """Calculate tissue-clipped tumor bands, ECM percentages, and immune densities."""

    edges = validate_distance_band_edges(config.distance_band_edges_um)
    tumor_annotation = dataset.get_region(config.tumor_region_role)
    ecm_annotation = dataset.get_region(config.ecm_region_role)
    tissue_annotation = dataset.get_region(config.tissue_region_role)
    if tumor_annotation is None:
        raise ValueError("Tumor region is required for Tumor-Immune Boundary Analysis.")
    if config.population_column not in dataset.frame.columns:
        raise ValueError(f"Population column does not exist: {config.population_column}")
    if not config.selected_populations:
        raise ValueError("Select at least one immune population.")
    if dataset.coordinate_unit.casefold() not in {"µm", "μm", "um"}:
        raise ValueError("Tumor-Immune Boundary Analysis requires cell and region coordinates in µm.")
    _raise_if_cancelled(cancel_event, "before it started")

    frame = dataset.frame
    sample_column = dataset.field_mapping.get("sample_id")
    if config.sample_id is not None and sample_column in frame.columns:
        frame = frame.loc[frame[sample_column].astype(str).eq(config.sample_id)]
    if frame.empty:
        raise ValueError("No cells are available for the selected sample.")
    numeric = frame[[dataset.x_column, dataset.y_column]].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
    frame = frame.loc[finite].copy()
    numeric = numeric.loc[finite]
    if frame.empty:
        raise ValueError("No cells have finite X/Y coordinates.")

    tumor = tumor_annotation.geometry
    ecm = ecm_annotation.geometry if ecm_annotation is not None else None
    tissue, domain_source = observation_domain(dataset, config.tissue_region_role)
    x = numeric[dataset.x_column].to_numpy(dtype=np.float64)
    y = numeric[dataset.y_column].to_numpy(dtype=np.float64)
    points = shapely.points(x, y)
    tumor_distances = _boundary_distances(points, tumor.boundary)
    inside_tumor = np.asarray(shapely.contains_xy(tumor, x, y), dtype=bool) | np.isclose(tumor_distances, 0.0)
    tumor_distances[inside_tumor] = 0.0
    in_tissue = np.asarray(shapely.intersects_xy(tissue, x, y), dtype=bool) if tissue is not None else np.ones(len(x), dtype=bool)
    ecm_distances = np.asarray(shapely.distance(points, ecm), dtype=np.float64) if ecm is not None else np.full(len(x), np.nan)
    if ecm is not None and not np.isfinite(ecm_distances).all():
        raise ValueError("ECM distance could not be calculated for every cell.")
    if progress:
        progress(25, f"Calculated tumor{' and ECM' if ecm is not None else ''} distances for {len(frame):,} cells")

    band_index = np.searchsorted(np.asarray(edges), tumor_distances, side="right") - 1
    band_index[np.isclose(tumor_distances, edges[-1])] = len(edges) - 2
    assigned = (~inside_tumor) & in_tissue & (tumor_distances >= edges[0]) & (tumor_distances <= edges[-1])
    band_index[~assigned] = -1
    population_values = frame[config.population_column]
    population_labels = [str(value) for value in config.selected_populations]

    buffers: dict[float, Any] = {}
    for position, edge in enumerate(edges):
        _raise_if_cancelled(cancel_event)
        buffers[edge] = tumor.buffer(edge)
        if progress:
            progress(25 + int(30 * (position + 1) / len(edges)), f"Built tumor boundary at {edge:g} µm")

    rows: list[dict[str, Any]] = []
    for index, (start, end) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        _raise_if_cancelled(cancel_event)
        band = buffers[end].difference(buffers[start])
        if tissue is not None:
            band = band.intersection(tissue)
        band_area_mm2 = float(band.area) / 1_000_000.0
        ecm_area_mm2 = float(band.intersection(ecm).area) / 1_000_000.0 if ecm is not None else np.nan
        in_band = band_index == index
        row: dict[str, Any] = {
            "Distance band": f"{start:g}–{end:g} µm",
            "Band start (µm)": start,
            "Band end (µm)": end,
            "Band midpoint (µm)": (start + end) / 2.0,
            "Band area (mm²)": band_area_mm2,
            "ECM area (mm²)": ecm_area_mm2,
            "ECM (%)": ecm_area_mm2 / band_area_mm2 * 100.0 if band_area_mm2 > 0 else np.nan,
            "Total cells": int(in_band.sum()),
        }
        for population, label in zip(config.selected_populations, population_labels, strict=True):
            is_population = population_values.eq(population).to_numpy(dtype=bool)
            count = int((in_band & is_population).sum())
            row[f"{label} count"] = count
            row[f"{label} density (cells/mm²)"] = count / band_area_mm2 if band_area_mm2 > 0 else np.nan
        rows.append(row)
        if progress:
            progress(55 + int(35 * (index + 1) / (len(edges) - 1)), f"Calculated band {start:g}–{end:g} µm")
    statistics = pd.DataFrame(rows)
    if ecm is None:
        statistics.drop(columns=["ECM area (mm²)", "ECM (%)"], inplace=True)

    summary_rows: list[dict[str, Any]] = []
    for population, label in zip(config.selected_populations, population_labels, strict=True):
        observed = statistics.loc[statistics[f"{label} count"] > 0, "Band end (µm)"]
        summary_rows.append(
            {
                "Measure": "Observed infiltration extent",
                "Population": label,
                "Value": float(observed.iloc[-1]) if not observed.empty else np.nan,
                "Unit": "µm",
                "Reaches analysis limit": bool(not observed.empty and observed.iloc[-1] == edges[-1]),
            }
        )
        summary_rows.append(
            {
                "Measure": "Total selected subtype cells",
                "Population": label,
                "Value": int(population_values.eq(population).sum()),
                "Unit": "cells",
                "Reaches analysis limit": False,
            }
        )
    summary = pd.DataFrame(summary_rows)

    cell_id_column = dataset.field_mapping.get("cell_id")
    cell_ids = frame[cell_id_column].to_numpy() if cell_id_column in frame.columns else frame.index.to_numpy()
    selected_mask = population_values.isin(config.selected_populations).to_numpy(dtype=bool)
    cell_distances = pd.DataFrame(
        {
            "CellID": cell_ids,
            "CellType": population_values.astype(str).to_numpy(),
            "X_um": x,
            "Y_um": y,
            "DistanceToTumor_um": tumor_distances,
            "DistanceBandIndex": band_index,
            "IsInsideTumor": inside_tumor,
            "IsInsideTissue": in_tissue,
            "DistanceToECM_um": ecm_distances,
        }
    )
    ecm_distance_table = cell_distances.loc[
        selected_mask, ["CellID", "CellType", "X_um", "Y_um", "DistanceToECM_um"]
    ].reset_index(drop=True)
    if ecm is None:
        ecm_distance_table = ecm_distance_table.iloc[:0].copy()
        cell_distances.drop(columns="DistanceToECM_um", inplace=True)
    if tissue_annotation is None:
        cell_distances.rename(columns={"IsInsideTissue": "IsInsideAnalysisDomain"}, inplace=True)
    valid_bands = int((statistics["Band area (mm²)"] > 0).sum())
    warnings: list[str] = []
    if ecm is None:
        warnings.append("No ECM annotation: immune density only; ECM fraction and distances are not calculated.")
    if tissue is None:
        warnings.append(
            "No Tissue or calibrated image extent: densities use full geometric band area, which may extend beyond observed tissue."
        )
    if valid_bands < len(statistics):
        warnings.append(f"{valid_bands} of {len(statistics)} configured distance bands contain valid tissue area.")
    spatial_metadata = dataset.metadata.get("spatial_metadata", {})
    y_axis_direction = spatial_metadata.get("y_axis_direction") if isinstance(spatial_metadata, dict) else None
    parameters: dict[str, Any] = {
        "analysis": "tumor_immune_boundary",
        "sample": config.sample_id,
        "tumor_region_source": tumor_annotation.source_filename,
        "ecm_region_source": ecm_annotation.source_filename if ecm_annotation else None,
        "ecm_region_role": ecm_annotation.role.value if ecm_annotation else None,
        "ecm_available": ecm is not None,
        "ecm_interpretation": "annotated ECM region" if ecm is not None else "not available",
        "tissue_region_source": tissue_annotation.source_filename if tissue_annotation else None,
        "tissue_region_role": tissue_annotation.role.value if tissue_annotation else None,
        "coordinate_units": dataset.coordinate_unit,
        "coordinate_columns": [dataset.x_column, dataset.y_column],
        "y_axis_direction": y_axis_direction,
        "distance_band_edges_um": list(edges),
        "band_boundary_policy": "[start, end), with the final band including its right endpoint",
        "population_column": config.population_column,
        "selected_populations": population_labels,
        "domain_source": domain_source,
        "valid_distance_bands": valid_bands,
        "configured_distance_bands": len(statistics),
        "outward_only": True,
        "tumor_inside_policy": "exclude from outward distance bands",
        "band_area_definition": "area((buffer(tumor,end)-buffer(tumor,start)) intersect available observation domain)",
        "ecm_percentage_definition": "area(band intersect ecm) / area(band) * 100" if ecm is not None else None,
        "density_definition": "population_count / band_area_mm2",
        "ecm_distance_definition": "zero inside ECM; otherwise shortest Euclidean distance to ECM geometry" if ecm is not None else None,
        "observed_extent_definition": "last band_end_um with count > 0; descriptive within configured analysis range",
        "software_version": __version__,
        "created_at": datetime.now(UTC).isoformat(),
        "warnings": warnings,
    }
    if progress:
        progress(100, "Tumor-Immune Boundary Analysis complete")
    return TumorImmuneBoundaryResult(statistics, cell_distances, ecm_distance_table, summary, parameters, warnings)


def _boundary_distances(points: np.ndarray, boundary: Any) -> np.ndarray:
    """Return exact nearest boundary distance via an indexed set of line components."""

    parts = list(boundary.geoms) if hasattr(boundary, "geoms") else [boundary]
    tree = shapely.STRtree(parts)
    indices, nearest = tree.query_nearest(points, return_distance=True, all_matches=False)
    result = np.full(len(points), np.nan, dtype=np.float64)
    result[np.asarray(indices[0], dtype=np.int64)] = np.asarray(nearest, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Tumor boundary distance could not be calculated for every cell.")
    return result


def _raise_if_cancelled(cancel_event: Event | None, suffix: str = "") -> None:
    if cancel_event is not None and cancel_event.is_set():
        detail = f" {suffix}" if suffix else "."
        raise RuntimeError(f"Tumor-Immune Boundary Analysis was cancelled{detail}")
