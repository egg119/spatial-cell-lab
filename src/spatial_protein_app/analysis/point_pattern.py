"""Memory-safe 2D Ripley K/L and legacy 3D analysis using an exact cKDTree."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from math import ceil, floor
from threading import Event
from typing import Literal

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import intersects_xy
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry

from spatial_protein_app import __version__
from spatial_protein_app.analysis.common import SpatialInput
from spatial_protein_app.analysis.populations import PopulationDefinition, population_mask
from spatial_protein_app.analysis.proximity_common import ProgressCallback, cell_ids, prepare_working_frame
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.point_pattern_results import PointPatternResult
from spatial_protein_app.models.regions import RegionAnnotation

PointPatternDimensions = Literal["2d", "3d"]
MAX_WINDOW_RADII = 10_001
MAX_WINDOW_CELLS = 1_000_000
MAX_TREE_QUERY_CALLS = 20_000
MAX_LEGACY_CELL_RADII = 10_000_000


@dataclass(frozen=True, slots=True)
class PointPatternConfig:
    """Population, distance-scale, and dimensional choices for Ripley L."""

    population: PopulationDefinition
    beginning_distance: float
    maximum_distance: float
    number_of_distance_steps: int
    sample_id: str | None = None
    dimensions: PointPatternDimensions = "2d"
    target_population: PopulationDefinition | None = field(default=None, kw_only=True)
    search_step: float | None = field(default=None, kw_only=True)
    marker_size: float = field(default=5.0, kw_only=True)
    observation_roi: RegionAnnotation | None = field(default=None, kw_only=True)
    roi_sample_id: str | None = field(default=None, kw_only=True)


def generate_cytomap_distance_thresholds(
    beginning_distance: float,
    maximum_distance: float,
    number_of_distance_steps: int,
) -> np.ndarray:
    """Generate CytoMAP-compatible endpoints with ``steps + 1`` radii."""

    beginning = float(beginning_distance)
    maximum = float(maximum_distance)
    if not np.isfinite(beginning) or beginning < 0:
        raise ValueError("Beginning distance must be a finite number greater than or equal to zero.")
    if not np.isfinite(maximum) or maximum <= beginning:
        raise ValueError("Maximum distance must be finite and greater than beginning distance.")
    if isinstance(number_of_distance_steps, bool) or not isinstance(number_of_distance_steps, (int, np.integer)):
        raise ValueError("Number of distance steps must be an integer.")
    steps = int(number_of_distance_steps)
    if steps < 1:
        raise ValueError("Number of distance steps must be at least 1.")
    increment = (maximum - beginning) / steps
    radii = beginning + increment * np.arange(steps + 1, dtype=np.float64)
    radii[-1] = maximum
    return radii


def count_ordered_pairs_strict(coordinates: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Count ordered distinct-cell pairs whose Euclidean distance is below each radius.

    The implementation never materializes a pairwise distance matrix. Distinct cells
    at identical coordinates remain valid zero-distance pairs; only the ``n`` row-self
    pairs contributed by a same-tree query are removed.
    """

    points = np.asarray(coordinates, dtype=np.float64)
    thresholds = np.asarray(radii, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in {2, 3}:
        raise ValueError("Coordinates must be an N×2 or N×3 array.")
    if not np.isfinite(points).all():
        raise ValueError("Pair-count coordinates must all be finite.")
    if thresholds.ndim != 1 or not np.isfinite(thresholds).all() or np.any(thresholds < 0):
        raise ValueError("Distance thresholds must be a finite one-dimensional non-negative array.")
    if len(thresholds) > 1 and np.any(np.diff(thresholds) < 0):
        raise ValueError("Distance thresholds must be sorted in ascending order.")
    if not len(points):
        return np.zeros(len(thresholds), dtype=np.int64)
    tree = cKDTree(points)
    effective = np.nextafter(thresholds, -np.inf)
    positive = thresholds > 0
    raw = np.zeros(len(thresholds), dtype=np.int64)
    if positive.any():
        raw[positive] = np.asarray(tree.count_neighbors(tree, effective[positive], cumulative=True), dtype=np.int64)
        raw[positive] -= len(points)
    return raw


def run_point_pattern(
    data: SpatialInput,
    config: PointPatternConfig,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> PointPatternResult:
    """Calculate uncorrected Ripley L and L(r)-r for one population and sample."""

    if config.search_step is not None:
        return _run_window_point_pattern(data, config, cancel_event=cancel_event, progress=progress)
    if config.dimensions == "3d" and config.target_population is not None and config.target_population != config.population:
        raise ValueError("3D Cross-K is not supported; use the original single-population 3D compatibility mode.")

    radii = generate_cytomap_distance_thresholds(
        config.beginning_distance,
        config.maximum_distance,
        config.number_of_distance_steps,
    )
    if config.dimensions not in {"2d", "3d"}:
        raise ValueError("Dimensions must be '2d' or '3d'.")
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Point-pattern analysis was cancelled before it started.")
    frame, mapping = prepare_working_frame(data, [config.sample_id] if config.sample_id else None)
    sample_column = mapping["sample_id"]
    sample_names = frame[sample_column].dropna().astype(str).unique().tolist()
    if len(sample_names) != 1:
        raise ValueError("Point-pattern analysis requires exactly one selected sample.")
    sample_name = sample_names[0]
    selected = population_mask(frame, config.population).to_numpy(dtype=bool)
    coordinate_roles = ("x", "y") if config.dimensions == "2d" else ("x", "y", "z")
    missing_roles = [role for role in coordinate_roles if mapping.get(role) not in frame.columns]
    if missing_roles:
        raise ValueError(f"{config.dimensions.upper()} analysis requires mapped coordinates: {', '.join(missing_roles).upper()}.")
    coordinate_columns = [mapping[role] for role in coordinate_roles]
    numeric = frame[coordinate_columns].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
    valid = selected & finite
    selected_count = int(selected.sum())
    valid_count = int(valid.sum())
    excluded_count = selected_count - valid_count
    if valid_count < 2:
        raise ValueError("Ripley L requires at least two selected cells with finite coordinates.")
    coordinates = numeric.loc[valid].to_numpy(dtype=np.float64)
    if progress:
        progress(15, f"Building cKDTree for {valid_count:,} cells")
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Point-pattern analysis was cancelled.")
    pair_counts = count_ordered_pairs_strict(coordinates, radii)
    if progress:
        progress(78, "Calculating Ripley L across distance scales")
    bounding_measure, bounding_region, measure_kind = _bounding_measure(coordinates, config.dimensions)
    n = valid_count
    constant = bounding_measure / (np.pi * n * (n - 1))
    l_r = np.sqrt(constant * pair_counts.astype(np.float64))
    l_minus_r = l_r - radii
    analysis_definition = "standard_2d" if config.dimensions == "2d" else "cytomap_compatible"
    statistics = pd.DataFrame(
        {
            "sample_id": sample_name,
            "population": config.population.label,
            "radius": radii,
            "pair_count": pair_counts,
            "L_r": l_r,
            "L_minus_r": l_minus_r,
            "dimensions": config.dimensions,
            "analysis_definition": analysis_definition,
        }
    )
    # Append only: the historical L calculation and column order above are kept
    # intact. The non-canonical 3D compatibility path must not acquire 2D K.
    if config.dimensions == "2d":
        statistics["K_r"] = bounding_measure * pair_counts.astype(np.float64) / (n * (n - 1))
        statistics["CSR_K_reference"] = np.pi * radii**2
    population_cells = pd.DataFrame(
        {
            "sample_id": sample_name,
            "cell_id": cell_ids(frame.loc[valid], mapping),
            "x": numeric.loc[valid, mapping["x"]].to_numpy(dtype=np.float64),
            "y": numeric.loc[valid, mapping["y"]].to_numpy(dtype=np.float64),
        }
    )
    if config.dimensions == "3d":
        population_cells["z"] = numeric.loc[valid, mapping["z"]].to_numpy(dtype=np.float64)
    warnings = ["No edge correction was applied; the bounding region is the selected-cell bounding box."]
    if excluded_count:
        warnings.append(f"Excluded {excluded_count:,} selected cells with non-finite coordinates.")
    if bounding_measure == 0:
        warnings.append(f"The selected-cell {bounding_region} has zero {measure_kind}; Ripley L values are zero.")
    if config.dimensions == "3d":
        warnings.append(
            "This is a CytoMAP-compatible calculation and is not a canonical 3D Ripley L statistic."
        )
    max_position = int(np.argmax(l_minus_r))
    min_position = int(np.argmin(l_minus_r))
    summary = pd.DataFrame(
        [
            {
                "sample_id": sample_name,
                "population": config.population.label,
                "valid_cells": valid_count,
                "excluded_cells": excluded_count,
                "dimensions": config.dimensions,
                "analysis_definition": analysis_definition,
                "bounding_region": bounding_region,
                "bounding_measure": bounding_measure,
                "maximum_L_minus_r": float(l_minus_r[max_position]),
                "radius_at_maximum": float(radii[max_position]),
                "minimum_L_minus_r": float(l_minus_r[min_position]),
                "radius_at_minimum": float(radii[min_position]),
            }
        ]
    )
    coordinate_unit = data.coordinate_unit if isinstance(data, SpatialDataset) else "unknown"
    increment = (config.maximum_distance - config.beginning_distance) / config.number_of_distance_steps
    parameters = {
        "analysis": "point_pattern",
        "method": "ripley_l",
        "sample": sample_name,
        "population": config.population.label,
        "phenotype_source": config.population.column,
        "coordinate_columns": coordinate_columns,
        "coordinate_unit": coordinate_unit,
        "dimensions": config.dimensions,
        "analysis_definition": analysis_definition,
        "beginning_distance": float(config.beginning_distance),
        "maximum_distance": float(config.maximum_distance),
        "number_of_distance_steps": int(config.number_of_distance_steps),
        "distance_increment": float(increment),
        "number_of_radii": len(radii),
        "bounding_region": bounding_region,
        "bounding_measure": float(bounding_measure),
        "bounding_measure_kind": measure_kind,
        "pair_condition": "distance < radius",
        "self_pairs": "excluded",
        "pair_counting": "ordered",
        "edge_correction": "none",
        "spatial_index": "scipy.spatial.cKDTree.count_neighbors",
        "valid_cells": valid_count,
        "excluded_non_finite_cells": excluded_count,
        "software_version": __version__,
        "created_at": datetime.now(UTC).isoformat(),
        "warnings": warnings,
        "compatibility_note": (
            "CytoMAP labels this plot as Ripley K, while its implementation plots the transformed L(d) quantity."
        ),
    }
    if config.dimensions == "2d":
        unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
        parameters.update({
            "primary_statistic": "K_r",
            "primary_figure": "ripley_k",
            "k_estimator_version": "self_k_2d_bbox_uncorrected_v1",
            "k_formula": "A * ordered_distinct_pair_count(distance < r) / (n * (n - 1))",
            "k_unit": f"{unit}²",
            "k_window_source": "selected-cell XY bounding box; not a tissue/GeoJSON observation window",
            "k_window_area": float(bounding_measure),
            "csr_k_reference_formula": "pi * r**2",
            "csr_k_reference_model": "homogeneous planar Poisson",
            "significance_test": "not performed",
            "legacy_l_figure": "ripley_l retains combined L(r) and L(r)-r; not renamed to K",
        })
    if progress:
        progress(100, "Point-pattern analysis complete")
    return PointPatternResult(statistics, population_cells, summary, parameters, warnings)


def _bounding_measure(coordinates: np.ndarray, dimensions: PointPatternDimensions) -> tuple[float, str, str]:
    ranges = np.ptp(coordinates, axis=0)
    xy_area = float(ranges[0] * ranges[1])
    if dimensions == "2d":
        return xy_area, "selected-cell XY bounding box", "area"
    if ranges[2] == 0:
        return xy_area, "selected-cell XY bounding box (constant Z)", "area"
    return float(xy_area * ranges[2]), "selected-cell XYZ bounding box", "volume"


def generate_window_radii(maximum_distance: float, search_step: float) -> np.ndarray:
    """Physical steps with exact 0/max endpoints and a documented short final interval."""
    maximum, step = float(maximum_distance), float(search_step)
    if not np.isfinite([maximum, step]).all() or min(maximum, step) <= 0:
        raise ValueError("Maximum search distance and physical search step must be finite and positive.")
    if maximum > np.sqrt(np.finfo(np.float64).max / np.pi):
        raise ValueError("Maximum distance overflows the finite planar CSR reference; reduce the distance.")
    ratio = maximum / step
    if not np.isfinite(ratio) or ratio > MAX_WINDOW_RADII:
        raise ValueError(f"Radius budget exceeded; at most {MAX_WINDOW_RADII:,} radii are supported. Increase the step.")
    intervals = floor(ratio)
    # Budget before allocation, including the potentially non-divisible endpoint.
    if intervals + 1 + int(intervals * step < maximum) > MAX_WINDOW_RADII:
        raise ValueError(f"Radius budget exceeded; at most {MAX_WINDOW_RADII:,} radii are supported. Increase the step.")
    radii = step * np.arange(intervals + 1, dtype=np.float64)
    return np.append(radii[radii < maximum], maximum)


def count_cross_pairs_strict(
    a: np.ndarray,
    b: np.ndarray,
    radii: np.ndarray,
    *,
    cancel_event: Event | None = None,
    progress: ProgressCallback | None = None,
) -> np.ndarray:
    """Exact A×B pair counts, bounded tree queries, no dense distance matrix or sampling.

    Inputs may share coordinates, but the caller must reject shared row identities
    for Cross-K. Same-population callers subtract row-self pairs at positive radii.
    """
    source, target = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    thresholds = np.asarray(radii, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != 2 or target.shape[1] != 2:
        raise ValueError("Cross counts require two N×2 coordinate arrays.")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Pair-count coordinates must be finite.")
    if (thresholds.ndim != 1 or not np.isfinite(thresholds).all() or np.any(thresholds < 0)
            or np.any(np.diff(thresholds) < 0)):
        raise ValueError("Radii must be finite, nonnegative and sorted.")
    _check_window_cancel(cancel_event)
    counts = np.zeros(len(thresholds), dtype=np.int64)
    if not len(source) or not len(target):
        return counts
    if len(source) + len(target) > 2 * MAX_WINDOW_CELLS:
        raise ValueError("Cell budget exceeded; split the sample or use an explicit smaller ROI.")
    if len(source) * len(target) > np.iinfo(np.int64).max:
        raise ValueError("Pair counts exceed the exact int64 safety budget.")
    positive = np.flatnonzero(thresholds > 0)
    source_chunks, radius_chunks = ceil(len(source) / 4096), ceil(len(positive) / 8)
    queries = source_chunks * radius_chunks
    if queries > MAX_TREE_QUERY_CALLS:
        raise ValueError("Tree-query budget exceeded; increase search step or reduce the analysis ROI.")
    tree_b = cKDTree(target)
    completed = 0
    for start in range(0, len(source), 4096):
        _check_window_cancel(cancel_event)
        tree_a = cKDTree(source[start:start + 4096])
        for offset in range(0, len(positive), 8):
            _check_window_cancel(cancel_event)
            indexes = positive[offset:offset + 8]
            counts[indexes] += np.asarray(
                tree_a.count_neighbors(tree_b, np.nextafter(thresholds[indexes], -np.inf), cumulative=True),
                dtype=np.int64,
            )
            completed += 1
            if progress:
                progress(20 + int(45 * completed / max(queries, 1)), "Counting exact common-window pairs")
    _check_window_cancel(cancel_event)
    return counts


def _check_window_cancel(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Point-pattern analysis was cancelled; no partial result was stored.")


def _observation_window(
    data: SpatialInput, config: PointPatternConfig, sample: str, finite_coordinates: np.ndarray,
) -> tuple[BaseGeometry, str, dict[str, object], list[str]]:
    """Resolve only explicit matched ROI, unambiguous Tissue, or per-sample bbox."""
    annotation = config.observation_roi
    warnings: list[str] = []
    source = "explicit_roi"
    if annotation is not None:
        if config.roi_sample_id != sample:
            raise ValueError("Explicit observation ROI must have a matching roi_sample_id for the selected Sample.")
    else:
        annotation = data.get_region("tissue") if isinstance(data, SpatialDataset) else None
        source = "tissue_roi"
        if annotation is not None and isinstance(data, SpatialDataset) and len(data.sample_values()) != 1:
            raise ValueError("Tissue ROI has no reliable Sample mapping in this multi-Sample dataset. Import Samples separately.")
    if annotation is not None:
        geometry = annotation.geometry
    else:
        source = "sample_bbox_proxy"
        if not len(finite_coordinates):
            raise ValueError("No valid Sample XY coordinates are available for an observation window.")
        geometry = box(*finite_coordinates.min(axis=0), *finite_coordinates.max(axis=0))
        warnings.append("Observation window is a proxy: current Sample all-finite-cell XY bbox, not confirmed tissue extent.")
    if (not isinstance(geometry, Polygon | MultiPolygon) or geometry.is_empty or not geometry.is_valid
            or not np.isfinite(geometry.bounds).all() or not np.isfinite(geometry.area) or geometry.area <= 0):
        raise ValueError("Observation window must be a valid, nonempty Polygon/MultiPolygon with finite positive area.")
    polygons = [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)
    provenance: dict[str, object] = {
        "window_source": source, "window_area": float(geometry.area), "window_bounds": list(geometry.bounds),
        "window_sample": sample, "window_role": annotation.role.value if annotation is not None else "proxy",
        "window_name": annotation.source_filename if annotation is not None else "all valid Sample cells bbox",
        "window_source_paths": [str(path) for path in annotation.source_paths] if annotation is not None else [],
        "window_component_count": len(polygons), "window_hole_count": sum(len(p.interiors) for p in polygons),
        "window_point_policy": "covers: include outer and hole boundaries, exclude hole interiors",
    }
    return geometry, source, provenance, warnings


def _run_window_point_pattern(
    data: SpatialInput, config: PointPatternConfig, *, cancel_event: Event | None, progress: ProgressCallback | None,
) -> PointPatternResult:
    """Append common-window Self/Cross data while retaining the legacy estimator intact."""
    _check_window_cancel(cancel_event)
    if config.dimensions != "2d":
        raise ValueError("Common-window Self/Cross-K is 2D only; use the existing 3D compatibility path without search_step.")
    if not np.isfinite(config.marker_size) or not 0 < config.marker_size <= 1000:
        raise ValueError("Cell point size must be finite and in (0, 1000]; it is display-only.")
    legacy_steps = config.number_of_distance_steps
    if (isinstance(legacy_steps, (int, np.integer)) and not isinstance(legacy_steps, bool)
            and legacy_steps >= MAX_WINDOW_RADII):
        raise ValueError("Legacy radius grid exceeds the common-window safety budget (10,000 intervals). "
                         "Reduce the legacy interval count; the original legacy API remains unchanged.")
    assert config.search_step is not None
    radii = generate_window_radii(config.maximum_distance, config.search_step)
    frame, mapping = prepare_working_frame(data, [config.sample_id] if config.sample_id else None)
    samples = frame[mapping["sample_id"]].dropna().astype(str).unique().tolist()
    if len(samples) != 1:
        raise ValueError("Point-pattern analysis requires exactly one selected Sample; Samples cannot be combined.")
    sample = samples[0]
    if any(mapping.get(role) not in frame.columns for role in ("x", "y")):
        raise ValueError("2D analysis requires mapped X and Y coordinates.")
    numeric = frame[[mapping["x"], mapping["y"]]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(numeric).all(axis=1)
    if int(finite.sum()) > MAX_WINDOW_CELLS:
        raise ValueError(f"Sample exceeds the {MAX_WINDOW_CELLS:,} finite-cell safety budget; split the sample.")
    geometry, source, provenance, warnings = _observation_window(data, config, sample, numeric[finite])
    covered = np.zeros(len(frame), dtype=bool)
    covered[finite] = intersects_xy(geometry, numeric[finite, 0], numeric[finite, 1])
    target_population = config.target_population if config.target_population is not None else config.population
    a_mask = population_mask(frame, config.population).to_numpy(dtype=bool) & covered
    b_mask = population_mask(frame, target_population).to_numpy(dtype=bool) & covered
    same = config.population == target_population
    if not same and np.any(a_mask & b_mask):
        raise ValueError("Cross-K populations overlap by row identity; choose disjoint CellTypes or the same Self-K population.")
    n_a, n_b = int(a_mask.sum()), int(b_mask.sum())
    if (same and n_a < 2) or (not same and min(n_a, n_b) < 1):
        raise ValueError("Insufficient cells in W: Self-K needs at least two A cells; Cross-K needs nonempty A and B.")
    if progress:
        progress(15, f"Resolved {source}: nA={n_a:,}, nB={n_b:,}; counting exact pairs")
    counts = count_cross_pairs_strict(numeric[a_mask], numeric[b_mask], radii, cancel_event=cancel_event, progress=progress)
    if same:
        counts[radii > 0] -= n_a
    denominator = n_a * (n_a - 1) if same else n_a * n_b
    with np.errstate(over="ignore", invalid="ignore"):
        observed = geometry.area * (counts.astype(np.float64) / denominator)
        reference = np.pi * radii**2
    if not np.isfinite(observed).all() or not np.isfinite(reference).all():
        raise ValueError("Common-window K/CSR values exceed finite numeric bounds; rescale coordinates explicitly.")
    table = pd.DataFrame({
        "sample_id": sample, "population_A": config.population.label, "population_B": target_population.label,
        "pattern_mode": "self" if same else "cross", "radius": radii, "pair_count_window": counts,
        "K_r_window": observed, "CSR_K_reference_window": reference,
        "n_A": n_a, "n_B": n_b, "window_area": float(geometry.area), "window_source": source,
    })
    _check_window_cancel(cancel_event)
    # Re-enter the untouched legacy branch with its original A / grid / bbox.
    # Do not filter it by W or substitute new radii. Valid Cross with one A is
    # not a valid legacy Self experiment; keep that absence explicit, not zero.
    legacy_status = "available: original A bbox and original radius grid"
    legacy_count = int((population_mask(frame, config.population).to_numpy(dtype=bool) & finite).sum())
    if (isinstance(legacy_steps, (int, np.integer)) and legacy_steps > 0
            and legacy_count * (int(legacy_steps) + 1) > MAX_LEGACY_CELL_RADII):
        raise ValueError("Legacy A-self cell/radius work exceeds the common-window safety budget. "
                         "Reduce the legacy interval count or split the Sample; no partial result was stored.")
    try:
        generate_cytomap_distance_thresholds(config.beginning_distance, config.maximum_distance, config.number_of_distance_steps)
    except ValueError as error:
        legacy_status = f"unavailable: legacy radius grid invalid ({error})"
    if legacy_count < 2:
        legacy_status = "unavailable: fewer than two finite A cells for legacy Self-K/L"
    if legacy_status.startswith("available"):
        result = run_point_pattern(data, replace(config, search_step=None, target_population=None), cancel_event=cancel_event)
    else:
        columns = ["sample_id", "population", "radius", "pair_count", "L_r", "L_minus_r", "dimensions",
                   "analysis_definition", "K_r", "CSR_K_reference"]
        result = PointPatternResult(pd.DataFrame(columns=columns), pd.DataFrame(), pd.DataFrame(), {
            "sample": sample, "population": config.population.label, "dimensions": "2d", "analysis_definition": "standard_2d",
            "coordinate_unit": data.coordinate_unit if isinstance(data, SpatialDataset) else "unknown",
            "created_at": datetime.now(UTC).isoformat(), "method": "ripley_l", "software_version": __version__,
        })
        warnings.append(legacy_status)
    _check_window_cancel(cancel_event)
    if result.warnings:
        warnings.extend(f"Legacy A-self only: {message}" for message in result.warnings)
    warnings.append("Common-window K is uncorrected and descriptive; no confidence interval, p-value or significance test.")
    unit_value = str(result.parameters["coordinate_unit"])
    unit = "coordinate units" if unit_value.casefold() == "unknown" else unit_value
    result.parameters.update(provenance)
    result.parameters.update({
        "primary_statistic": "K_r_window", "primary_figure": "ripley_k_window", "pattern_mode": "self" if same else "cross",
        "population_A": config.population.label, "population_B": target_population.label, "n_A": n_a, "n_B": n_b,
        "search_step": float(config.search_step), "window_maximum_distance": float(config.maximum_distance),
        "window_radii": radii.tolist(), "window_number_of_radii": len(radii),
        "window_radius_policy": "0, physical steps, exact maximum; append short tail if not divisible",
        "window_pair_condition": "distance < radius", "window_pair_denominator": denominator,
        "window_pair_counting": "ordered distinct rows" if same else "A x B disjoint rows",
        "window_k_estimator_version": "common_window_2d_uncorrected_v2", "window_k_unit": f"{unit}²",
        "window_k_formula": "area(W) * pair_count_window / " + ("[nA*(nA-1)]" if same else "[nA*nB]"),
        "window_area_unit": f"{unit}²", "window_finite_sample_cells": int(finite.sum()),
        "window_excluded_nonfinite": int((~finite).sum()), "window_excluded_outside": int((finite & ~covered).sum()),
        "marker_size": float(config.marker_size), "display_max_points": 100_000, "display_seed": 42,
        "display_sampling": "deterministic stratified A/B/Other display only; statistics full eligible population",
        "radius_circle_max_centers": n_a, "radius_circle_count": n_a,
        "radius_circle_policy": "maximum search radius around every eligible A cell in W; no circle sampling",
        "curve_display_policy": "first positive sampled radius; full statistics retain radius zero; K values not rebased",
        "curve_display_min_radius": float(radii[1]),
        "legacy_status": legacy_status, "legacy_population": config.population.label,
        "legacy_semantics": "statistics and legacy K/L use full Sample A bbox and original radius grid, not W or Cross counts",
        "significance_test": "not performed", "edge_correction": "none",
        "window_budgets": {"max_radii": MAX_WINDOW_RADII, "max_finite_sample_cells": MAX_WINDOW_CELLS,
                           "max_tree_query_calls": MAX_TREE_QUERY_CALLS, "source_chunk": 4096, "radii_chunk": 8,
                           "legacy_max_cell_radius_product": MAX_LEGACY_CELL_RADII},
        "warnings": warnings,
    })
    result.warnings = warnings
    result.window_statistics = table
    result.window_geometry = geometry
    result.window_cells = pd.DataFrame({
        "sample_id": sample, "cell_id": cell_ids(frame.loc[covered], mapping),
        "row_key": frame.loc[covered, "_spatial_row_key"].to_numpy(),
        "x": numeric[covered, 0], "y": numeric[covered, 1], "is_A": a_mask[covered], "is_B": b_mask[covered],
    })
    if progress:
        progress(100, "Common-window Self/Cross-K complete; legacy results retained separately")
    return result
