"""Shared coordinate, sample, and provenance helpers for Phase 2A analyses."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd

from spatial_protein_app import __version__
from spatial_protein_app.analysis.common import SpatialInput, source_frame
from spatial_protein_app.models.dataset import SpatialDataset

AnalysisMode = Literal["normal", "cytomap_compatibility"]
CoordinateDimensions = Literal["2d", "3d"]
ProgressCallback = Callable[[int, str], None]


def prepare_working_frame(data: SpatialInput, sample_ids: list[str] | None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return selected samples with stable positional row identities."""

    frame, mapping = source_frame(data)
    for role in ("x", "y", "z", "sample_id", "cell_id"):
        if role not in mapping and role in frame.columns:
            mapping[role] = role
    frame.insert(0, "_spatial_row_key", np.arange(len(frame), dtype=np.int64))
    sample_column = mapping.get("sample_id")
    if sample_column is None or sample_column not in frame.columns:
        sample_column = "_spatial_sample_id"
        frame[sample_column] = "sample_001"
        mapping["sample_id"] = sample_column
    if sample_ids:
        selected = {str(value) for value in sample_ids}
        frame = frame.loc[frame[sample_column].astype(str).isin(selected)].copy()
    if frame.empty:
        raise ValueError("No rows remain after applying the selected sample filter.")
    return frame, mapping


def coordinate_matrix(
    frame: pd.DataFrame,
    mapping: dict[str, str],
    dimensions: CoordinateDimensions,
    mode: AnalysisMode,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
    """Return finite coordinate rows, display Z values, and any fallback warning."""

    x_column = mapping.get("x")
    y_column = mapping.get("y")
    if x_column not in frame.columns or y_column not in frame.columns:
        raise ValueError("Mapped X and Y coordinate columns are required.")
    x = pd.to_numeric(frame[x_column], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(frame[y_column], errors="coerce").to_numpy(dtype=np.float64)
    valid_xy = np.isfinite(x) & np.isfinite(y)
    z_column = mapping.get("z")
    raw_z = (
        pd.to_numeric(frame[z_column], errors="coerce").to_numpy(dtype=np.float64)
        if z_column in frame.columns
        else np.full(len(frame), np.nan, dtype=np.float64)
    )
    warning: str | None = None
    if dimensions == "2d":
        return np.column_stack((x, y)), valid_xy, raw_z, warning
    finite_z = np.isfinite(raw_z)
    if finite_z.any():
        valid = valid_xy & finite_z
        return np.column_stack((x, y, raw_z)), valid, raw_z, warning
    if mode != "cytomap_compatibility":
        raise ValueError("3D normal mode requires a mapped Z column with finite values.")
    z = np.zeros(len(frame), dtype=np.float64)
    warning = "No finite Z values were available; CytoMAP compatibility mode used Z = 0."
    return np.column_stack((x, y, z)), valid_xy, z, warning


def cell_ids(frame: pd.DataFrame, mapping: dict[str, str]) -> np.ndarray:
    """Return mapped cell IDs, falling back to preserved source rows."""

    column = mapping.get("cell_id")
    if column in frame.columns:
        return frame[column].to_numpy(copy=True)
    if "source_row_number" in frame.columns:
        return frame["source_row_number"].to_numpy(copy=True)
    return frame["_spatial_row_key"].to_numpy(copy=True)


def base_parameters(
    data: SpatialInput,
    mapping: dict[str, str],
    *,
    analysis: str,
    mode: AnalysisMode,
    dimensions: CoordinateDimensions,
    phenotype_source: str | None,
    source_population: str,
    target_population: str,
    sample_ids: list[str] | None,
    self_exclusion: bool,
) -> dict[str, Any]:
    """Build a reproducibility snapshot shared by validation exports."""

    source_file = str(data.source_path) if isinstance(data, SpatialDataset) else None
    coordinate_unit = data.coordinate_unit if isinstance(data, SpatialDataset) else "unknown"
    return {
        "analysis": analysis,
        "source_file": source_file,
        "coordinate_columns": {role: mapping.get(role) for role in ("x", "y", "z")},
        "coordinate_unit": coordinate_unit,
        "dimension_mode": dimensions,
        "phenotype_source": phenotype_source,
        "source_population": source_population,
        "target_population": target_population,
        "radius": None,
        "grid_step": None,
        "neighborhood_geometry": None,
        "boundary_condition": "not applicable",
        "sample_ids": sample_ids or [],
        "self_exclusion": self_exclusion,
        "software_version": __version__,
        "analysis_mode": mode,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }


def describe_values(values: pd.Series, value_name: str) -> pd.DataFrame:
    """Return count, central tendency, spread, bounds, and quartiles."""

    numeric = pd.to_numeric(values, errors="coerce")
    finite = numeric[np.isfinite(numeric.to_numpy(dtype=np.float64))]
    if finite.empty:
        statistics = {key: np.nan for key in ("mean", "median", "std", "min", "max", "q25", "q75")}
        statistics["count"] = 0
    else:
        statistics = {
            "count": int(finite.count()),
            "mean": float(finite.mean()),
            "median": float(finite.median()),
            "std": float(finite.std(ddof=1)),
            "min": float(finite.min()),
            "max": float(finite.max()),
            "q25": float(finite.quantile(0.25)),
            "q75": float(finite.quantile(0.75)),
        }
    return pd.DataFrame([{"metric": value_name, **statistics}])
