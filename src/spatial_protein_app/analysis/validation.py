"""Numerical comparison against CytoMAP-exported validation tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from spatial_protein_app.models.spatial_results import ValidationComparisonResult


@dataclass(frozen=True, slots=True)
class ComparisonConfig:
    """Value columns and numerical tolerances for validation comparison."""

    ours_value_column: str
    cytomap_value_column: str | None = None
    integer_values: bool = False
    absolute_tolerance: float = 1e-6
    relative_tolerance: float = 1e-6


def compare_with_cytomap(
    ours: pd.DataFrame,
    cytomap: pd.DataFrame,
    config: ComparisonConfig,
) -> ValidationComparisonResult:
    """Match by cell ID when possible, otherwise by coordinates, then compare values."""

    if config.ours_value_column not in ours.columns:
        raise ValueError(f"Our result column does not exist: {config.ours_value_column}")
    if config.absolute_tolerance < 0 or config.relative_tolerance < 0:
        raise ValueError("Comparison tolerances cannot be negative.")
    reference_value = config.cytomap_value_column or _guess_reference_value_column(
        cytomap, config.ours_value_column, config.integer_values
    )
    if reference_value not in cytomap.columns:
        raise ValueError(f"CytoMAP result column does not exist: {reference_value}")
    matched, strategy = _match_rows(ours, cytomap, config.absolute_tolerance)
    matched_reference_value = f"{reference_value}_cytomap" if f"{reference_value}_cytomap" in matched.columns else reference_value
    ours_values = pd.to_numeric(matched[config.ours_value_column], errors="coerce").to_numpy(dtype=np.float64)
    reference_values = pd.to_numeric(matched[matched_reference_value], errors="coerce").to_numpy(dtype=np.float64)
    comparable = np.isfinite(ours_values) & np.isfinite(reference_values)
    absolute_difference = np.full(len(matched), np.nan, dtype=np.float64)
    absolute_difference[comparable] = np.abs(ours_values[comparable] - reference_values[comparable])
    relative_difference = np.full(len(matched), np.nan, dtype=np.float64)
    nonzero_reference = comparable & (reference_values != 0)
    relative_difference[nonzero_reference] = absolute_difference[nonzero_reference] / np.abs(reference_values[nonzero_reference])
    relative_difference[comparable & (reference_values == 0) & (absolute_difference == 0)] = 0.0
    relative_difference[comparable & (reference_values == 0) & (absolute_difference > 0)] = np.inf
    if config.integer_values:
        within = comparable & (absolute_difference == 0)
    else:
        within = comparable & np.isclose(
            ours_values,
            reference_values,
            atol=config.absolute_tolerance,
            rtol=config.relative_tolerance,
        )
    output = matched.copy()
    output = output.rename(columns={config.ours_value_column: "ours", matched_reference_value: "cytomap"})
    output["absolute_difference"] = absolute_difference
    output["relative_difference"] = relative_difference
    output["within_tolerance"] = within
    compared_count = int(comparable.sum())
    exact_count = int((comparable & (absolute_difference == 0)).sum())
    within_count = int(within.sum())
    summary: dict[str, Any] = {
        "rows_in_ours": len(ours),
        "rows_compared": compared_count,
        "unmatched_or_non_numeric": len(ours) - compared_count,
        "exact_matches": exact_count,
        "matches_within_tolerance": within_count,
        "mismatches": compared_count - within_count,
        "maximum_absolute_difference": float(np.nanmax(absolute_difference)) if compared_count else np.nan,
        "mean_absolute_difference": float(np.nanmean(absolute_difference)) if compared_count else np.nan,
        "match_strategy": strategy,
        "status": "PASS" if compared_count == len(ours) and within_count == compared_count else "FAIL",
    }
    parameters: dict[str, Any] = {
        "ours_value_column": config.ours_value_column,
        "cytomap_value_column": reference_value,
        "integer_values": config.integer_values,
        "absolute_tolerance": config.absolute_tolerance,
        "relative_tolerance": config.relative_tolerance,
        "match_strategy": strategy,
    }
    return ValidationComparisonResult(output, summary, parameters)


def _match_rows(ours: pd.DataFrame, cytomap: pd.DataFrame, coordinate_tolerance: float) -> tuple[pd.DataFrame, str]:
    ours_id = _find_column(ours, ("cell_id", "chid", "objectid", "source_row_number"))
    reference_id = _find_column(cytomap, ("cell_id", "chid", "objectid", "source_row_number"))
    if ours_id is not None and reference_id is not None:
        left = ours.copy()
        right = cytomap.copy()
        left["_match_key"] = _normalized_id(left[ours_id])
        right["_match_key"] = _normalized_id(right[reference_id])
        right = right.drop_duplicates("_match_key", keep="first")
        return left.merge(right, on="_match_key", how="left", suffixes=("", "_cytomap")), f"cell ID ({ours_id} ↔ {reference_id})"

    ours_coordinates = _coordinate_columns(ours)
    reference_coordinates = _coordinate_columns(cytomap)
    if len(ours_coordinates) < 2 or len(reference_coordinates) < 2:
        raise ValueError("Could not match rows: provide a cell ID or X/Y coordinate columns in both tables.")
    dimensions = min(len(ours_coordinates), len(reference_coordinates), 3)
    left = ours.copy()
    right = cytomap.copy()
    left_coords = left[ours_coordinates[:dimensions]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    right_coords = right[reference_coordinates[:dimensions]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    valid_left = np.isfinite(left_coords).all(axis=1)
    valid_right = np.isfinite(right_coords).all(axis=1)
    reference_positions = np.flatnonzero(valid_right)
    matched_reference = np.full(len(left), -1, dtype=np.int64)
    if len(reference_positions) and valid_left.any():
        tree = cKDTree(right_coords[valid_right])
        distances, positions = tree.query(left_coords[valid_left], k=1)
        accepted = distances <= coordinate_tolerance
        left_positions = np.flatnonzero(valid_left)
        matched_reference[left_positions[accepted]] = reference_positions[np.asarray(positions, dtype=np.int64)[accepted]]
    right = right.add_suffix("_cytomap")
    aligned = right.reindex(matched_reference).reset_index(drop=True)
    aligned.loc[matched_reference < 0, :] = np.nan
    return pd.concat([left.reset_index(drop=True), aligned], axis=1), f"coordinates ({dimensions}D, tolerance {coordinate_tolerance:g})"


def _guess_reference_value_column(frame: pd.DataFrame, ours_column: str, integer_values: bool) -> str:
    if ours_column in frame.columns:
        return ours_column
    normalized = {_normalize_name(column): str(column) for column in frame.columns}
    prefixes = ("localdensityof", "localcount", "ncells") if integer_values else ("distto", "nearestdistance", "distance")
    for normalized_name, column in normalized.items():
        if any(normalized_name.startswith(prefix) for prefix in prefixes):
            return column
    numeric = [str(column) for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])]
    excluded = set(_coordinate_columns(frame)) | {column for column in numeric if _normalize_name(column) in {"chid", "cellid", "objectid"}}
    candidates = [column for column in numeric if column not in excluded]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError("Could not identify the CytoMAP value column automatically; select it explicitly.")


def _find_column(frame: pd.DataFrame, normalized_candidates: tuple[str, ...]) -> str | None:
    columns = {_normalize_name(column): str(column) for column in frame.columns}
    for candidate in normalized_candidates:
        normalized_candidate = _normalize_name(candidate)
        if normalized_candidate in columns:
            return columns[normalized_candidate]
    return None


def _coordinate_columns(frame: pd.DataFrame) -> list[str]:
    result: list[str] = []
    normalized = {_normalize_name(column): str(column) for column in frame.columns}
    for axis in ("x", "y", "z"):
        for candidate in (axis, f"position{axis}", f"centroid{axis}", f"{axis}coordinate"):
            if candidate in normalized:
                result.append(normalized[candidate])
                break
    return result


def _normalized_id(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().sum() == values.notna().sum():
        return numeric.astype("Float64")
    return values.astype("string").str.strip()


def _normalize_name(value: object) -> str:
    return "".join(character for character in str(value).casefold() if character.isalnum())
