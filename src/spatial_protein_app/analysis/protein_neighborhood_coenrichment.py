"""ECM-restricted grid median abundances followed by pairwise Spearman correlation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
import shapely
from scipy.stats import spearmanr

from spatial_protein_app import __version__
from spatial_protein_app.analysis.neighborhood import regular_grid_centers
from spatial_protein_app.analysis.proximity_common import ProgressCallback
from spatial_protein_app.analysis.spatial_index import SpatialIndex
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.protein_coenrichment_results import ProteinNeighborhoodCoenrichmentResult

PREFIX = "CellMean_"


@dataclass(frozen=True, slots=True)
class ProteinNeighborhoodCoenrichmentConfig:
    selected_protein_columns: tuple[str, ...]
    radius_um: float = 50.0
    grid_spacing_um: float = 25.0
    analysis_region_role: str = "ecm"
    max_grid_centers: int = 1_000_000


def protein_columns(dataset: SpatialDataset) -> list[str]:
    """No expression-mapping or alternative-prefix fallback is permitted."""
    return [str(column) for column in dataset.frame.columns if str(column).startswith(PREFIX)]


def _check_cancel(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Protein neighborhood co-enrichment was cancelled.")


def run_protein_neighborhood_coenrichment(
    dataset: SpatialDataset,
    config: ProteinNeighborhoodCoenrichmentConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> ProteinNeighborhoodCoenrichmentResult:
    """Use only ROI cells and ROI centers; never infer an ECM from other annotations."""
    _check_cancel(cancel_event)
    if config.analysis_region_role not in {"ecm", "stroma"}:
        raise ValueError("Protein co-enrichment requires ECM or explicitly selected Stroma, not a tumor buffer.")
    region = dataset.get_region(config.analysis_region_role)
    if region is None:
        raise ValueError("Protein–Protein Neighborhood Co-enrichment requires an ECM region.")
    available = protein_columns(dataset)
    if not available:
        raise ValueError("No CellMean_* protein-expression columns were found. This analysis requires CellMean_* features.")
    columns = list(config.selected_protein_columns)
    if len(set(columns)) < 2:
        raise ValueError("Please select at least two protein features.")
    if len(set(columns)) != len(columns) or any(column not in available for column in columns):
        raise ValueError("Select distinct existing CellMean_* protein columns only.")
    for name, value in (("Neighborhood radius", config.radius_um), ("Grid spacing", config.grid_spacing_um)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number.")
    if dataset.coordinate_unit.casefold() not in {"µm", "μm", "um"}:
        raise ValueError("Protein neighborhood co-enrichment requires X/Y coordinates in µm.")
    frame = dataset.frame
    xy = frame[[dataset.x_column, dataset.y_column]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(xy).all(axis=1)
    mask = np.zeros(len(frame), dtype=bool)
    mask[finite] = shapely.intersects_xy(region.geometry, xy[finite, 0], xy[finite, 1])
    if not mask.any():
        raise ValueError("No finite-coordinate cells are inside the selected ECM/Stroma region.")
    cells = frame.loc[mask].copy()
    xy = xy[mask]
    values = cells[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    values[~np.isfinite(values)] = np.nan
    missing = np.isnan(values).sum(axis=0)
    warnings = [f"{column}: {int(count)} invalid values ignored during median aggregation."
                for column, count in zip(columns, missing, strict=True) if count]
    for index, column in enumerate(columns):
        if missing[index] == len(cells):
            warnings.append(f"{column}: no finite expression values in the analysis region; correlations are undefined.")
    xmin, ymin, xmax, ymax = region.geometry.bounds
    centers = regular_grid_centers(np.asarray([[xmin, ymin], [xmax, ymax]]), config.grid_spacing_um, config.max_grid_centers)
    centers = centers[np.asarray(shapely.intersects_xy(region.geometry, centers[:, 0], centers[:, 1]), dtype=bool)]
    if not len(centers):
        raise ValueError("No valid grid centers inside the selected region. Reduce grid spacing.")
    sample_column = dataset.field_mapping.get("sample_id")
    samples = cells[sample_column].fillna("unassigned").astype(str).to_numpy() if sample_column in cells else np.full(len(cells), "sample")
    sample_names = sorted(set(samples.tolist()))
    total = len(centers) * len(sample_names)
    if total > config.max_grid_centers:
        raise ValueError("Combined sample grids exceed max_grid_centers; increase grid spacing.")
    rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    for sample in sample_names:
        selected = samples == sample
        spatial_index = SpatialIndex(xy[selected], np.arange(int(selected.sum())))
        sample_values = values[selected]
        for center in centers:
            _check_cancel(cancel_event)
            members = spatial_index.radius_members(center, config.radius_um)
            row: dict[str, Any] = {
                "NeighborhoodID": f"N{len(grid_rows) + 1:04d}", "Sample": sample,
                "Center_X_um": float(center[0]), "Center_Y_um": float(center[1]), "n_cells": len(members),
            }
            grid_rows.append(row.copy())
            if len(members):
                for feature, column in enumerate(columns):
                    local = sample_values[members, feature]
                    valid = local[np.isfinite(local)]
                    row[column] = float(np.median(valid)) if len(valid) else np.nan
                rows.append(row)
            if progress and len(grid_rows) % 100 == 0:
                progress(int(80 * len(grid_rows) / total), "Aggregating neighborhood protein medians")
    if not rows:
        raise ValueError("All neighborhoods are empty. Increase radius or reduce grid spacing.")
    abundance = pd.DataFrame(rows)
    matrix = pd.DataFrame(np.nan, index=columns, columns=columns)
    pairs: list[dict[str, Any]] = []
    for i, a in enumerate(columns):
        for j in range(i, len(columns)):
            _check_cancel(cancel_event)
            b = columns[j]
            both = abundance[[a, b]].to_numpy(dtype=float)
            both = both[np.isfinite(both).all(axis=1)]
            n = len(both)
            status = "OK"
            rho = np.nan
            if n < 3:
                status = "Insufficient finite neighborhoods (minimum 3)"
            elif np.ptp(both[:, 0]) == 0 or np.ptp(both[:, 1]) == 0:
                status = "Constant abundance vector; Spearman undefined"
            else:
                rho = float(spearmanr(both[:, 0], both[:, 1]).statistic)
            matrix.loc[a, b] = matrix.loc[b, a] = rho
            if status != "OK":
                warnings.append(f"{a} / {b}: {status}.")
            if i != j:
                pairs.append({"Protein A": a, "Protein B": b, "Correlation": rho, "Method": "Spearman",
                              "N neighborhoods": n, "Status": status})
    spatial_metadata = dataset.metadata.get("spatial_metadata", {})
    interpretation = region.metadata.get("interpretation")
    if interpretation is None and isinstance(spatial_metadata, dict):
        interpretation = spatial_metadata.get(f"{config.analysis_region_role}_interpretation")
    parameters: dict[str, Any] = {
        "analysis": "protein_protein_neighborhood_coenrichment",
        "metric": "Spearman correlation of neighborhood median abundances",
        "analysis_region_role": config.analysis_region_role, "analysis_region_source": region.source_filename,
        "analysis_region_metadata": dict(region.metadata),
        "spatial_metadata": spatial_metadata,
        "region_interpretation": interpretation or f"user-supplied {config.analysis_region_role} annotation",
        "coordinate_units": dataset.coordinate_unit, "coordinate_columns": [dataset.x_column, dataset.y_column],
        "neighborhood_mode": "grid_centered", "radius_um": config.radius_um, "grid_spacing_um": config.grid_spacing_um,
        "protein_feature_prefix": PREFIX, "selected_protein_columns": columns,
        "aggregation": "median", "correlation_method": "spearman", "empty_neighborhood_policy": "exclude",
        "minimum_neighborhoods_for_correlation": 3, "pixel_level_colocalization": False,
        "pearson_used": False, "manders_used": False, "software_version": __version__,
        "created_at": datetime.now(UTC).isoformat(), "cell_and_center_filter": "ROI covers XY (boundary inclusive)",
        "boundary_condition": "distance <= radius", "grid_origin_um": [xmin, ymin],
        "n_total_grid_centers": total, "n_valid_neighborhoods": len(rows), "n_empty_neighborhoods": total - len(rows),
        "n_cells_in_region": len(cells), "sample_ids": sample_names,
        "sample_policy": "independent neighborhoods per sample; correlate pooled neighborhood abundances",
        "missing_value_policy": "ignore non-finite expression; pairwise finite abundance rows",
        "diagonal_policy": "self-correlation 1 only if defined; NaN for insufficient/constant vectors",
        "valid_abundance_neighborhoods_per_protein": {c: int(abundance[c].notna().sum()) for c in columns},
        "spatial_index": "SpatialIndex/cKDTree; existing regular_grid_centers",
        "max_grid_centers": config.max_grid_centers,
    }
    if progress:
        progress(100, "Protein neighborhood co-enrichment complete")
    return ProteinNeighborhoodCoenrichmentResult(abundance, matrix, pd.DataFrame(pairs), pd.DataFrame(grid_rows), parameters, warnings)
