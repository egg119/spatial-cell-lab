"""Grid pair counts and exact moments of a fixed-position random-label null.

Approved 2026-10-17: no Monte Carlo B/seed, no Pearson r or significance claim.
The indicator expansion is validated against exhaustive label assignments.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from fractions import Fraction
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from spatial_protein_app.analysis.cell_graph import Progress, check_cancel, require_positive_integer
from spatial_protein_app.models.cell_graph_results import GraphSafetyLimit
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.grid_cooccurrence_results import GridCooccurrenceConfig, GridCooccurrenceResult

VERSION = "grid-cooccurrence-exact-random-label-moments-v1"


def _sample_cells(dataset: SpatialDataset, config: GridCooccurrenceConfig) -> pd.DataFrame:
    if len(dataset.frame) > config.max_cells:
        raise GraphSafetyLimit("Grid input cell budget exceeded before allocation; import a smaller dataset.")
    mapping, raw = dataset.field_mapping, dataset.frame
    if any(mapping.get(k) not in raw for k in ("x", "y")) or config.cell_type_column not in raw:
        raise ValueError("Mapped X/Y and a valid CellType field are required.")
    for key in ("sample_id", "cell_id"):
        if key in mapping and mapping[key] not in raw:
            raise ValueError(f"Mapped {key} column is missing.")
    samples = raw[mapping["sample_id"]] if "sample_id" in mapping else pd.Series("sample_001", index=raw.index)
    if samples.isna().any():
        raise ValueError("Missing Sample IDs must be resolved before grid analysis.")
    identities = samples.map(lambda v: (type(v).__name__, str(v)))
    if identities.groupby(samples.astype(str)).nunique().gt(1).any():
        raise ValueError("Ambiguous Sample IDs stringify to the same value.")
    available = sorted(samples.astype(str).unique())
    sample = config.sample_id
    if sample is None:
        if len(available) != 1:
            raise ValueError("Select exactly one Sample; grid cooccurrence never pools Samples.")
        sample = available[0]
    if sample not in available:
        raise ValueError("Selected Sample is absent.")
    positions = np.flatnonzero(samples.astype(str).eq(sample).to_numpy())
    frame = raw.iloc[positions]
    result = pd.DataFrame({"row_key": positions, "sample_id": sample,
        "cell_id": frame[mapping["cell_id"]].to_numpy() if "cell_id" in mapping else positions.astype(str),
        "x": pd.to_numeric(frame[mapping["x"]], errors="coerce").to_numpy(dtype=float),
        "y": pd.to_numeric(frame[mapping["y"]], errors="coerce").to_numpy(dtype=float),
        "cell_type": frame[config.cell_type_column].to_numpy()})
    if result.cell_id.isna().any() or result.cell_id.astype(str).duplicated().any():
        raise ValueError("CellID must be nonmissing and unique within the selected Sample.")
    typed = result.cell_type.dropna()
    if typed.map(lambda v: (type(v).__name__, str(v))).groupby(typed.astype(str)).nunique().gt(1).any():
        raise ValueError("Ambiguous CellType values stringify to the same label; normalize the field first.")
    result["cell_id"] = result.cell_id.astype(str)
    result["cell_type"] = result.cell_type.map(lambda v: str(v) if pd.notna(v) else None)
    return result.sort_values("cell_id", kind="stable").reset_index(drop=True)


def _window(dataset: SpatialDataset, config: GridCooccurrenceConfig, cells: pd.DataFrame) -> tuple[BaseGeometry, dict[str, Any]]:
    sample = str(cells.sample_id.iloc[0])
    annotation = config.observation_roi
    source = "explicit_roi"
    if annotation is not None:
        if config.roi_sample_id != sample:
            raise ValueError("Explicit ROI must have a matching roi_sample_id.")
    else:
        annotation = dataset.get_region("tissue")
        source = "tissue_roi"
        if annotation is not None and len(dataset.sample_values()) != 1:
            raise ValueError("Tissue ROI has no reliable Sample mapping in multi-Sample data; "
                             "import Samples separately or pass a matched ROI.")
    if annotation is not None:
        geometry = annotation.geometry
    else:
        source = "sample_bbox_proxy"
        xy = cells[["x", "y"]].to_numpy()
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            raise ValueError("No finite Sample coordinates for an observation window.")
        geometry = box(*xy.min(axis=0), *xy.max(axis=0))
    if (not isinstance(geometry, Polygon | MultiPolygon) or geometry.is_empty or not geometry.is_valid
            or not np.isfinite(geometry.bounds).all() or not np.isfinite(geometry.area) or geometry.area <= 0):
        raise ValueError("Window must be a valid positive-area Polygon/MultiPolygon in the same coordinate system.")
    return geometry, {"window_source": source, "window_area": float(geometry.area), "window_bounds": list(geometry.bounds),
        "window_wkb": geometry.wkb_hex, "window_sample": sample,
        "window_role": annotation.role.value if annotation else "proxy",
        "window_components": len(geometry.geoms) if isinstance(geometry, MultiPolygon) else 1,
        "window_holes": sum(len(p.interiors) for p in geometry.geoms) if isinstance(geometry, MultiPolygon)
                        else len(geometry.interiors),
        "window_source_paths": [str(p) for p in annotation.source_paths] if annotation else [],
        "window_point_policy": "covers: outer and hole boundaries included, hole interiors excluded"}


def grid_input_fingerprint(dataset: SpatialDataset, config: GridCooccurrenceConfig) -> str:
    """Fresh content check for cached GUI exports/late workers, excluding display settings."""
    cells = _sample_cells(dataset, config)
    geometry, provenance = _window(dataset, config, cells)
    digest = hashlib.sha256(pd.util.hash_pandas_object(cells.drop(columns="row_key"), index=False).to_numpy(dtype="<u8").tobytes())
    digest.update(json.dumps([dataset.coordinate_unit, config.cell_type_column, sorted(config.selected_types or ()),
                             config.grid_shape, config.side_length, provenance], sort_keys=True).encode())
    digest.update(geometry.wkb)
    return digest.hexdigest()


def build_clipped_grid(window: BaseGeometry, config: GridCooccurrenceConfig, *, cancel_event: Event | None = None,
                       progress: Progress | None = None) -> tuple[tuple[BaseGeometry, ...], pd.DataFrame]:
    """Shared hex vertices use integer lattice coordinates, avoiding trigonometric cracks."""
    side, kind = config.side_length, config.grid_shape
    x0, y0, x1, y1 = window.bounds
    if max(abs(v) for v in window.bounds) / side > 1e12:
        raise GraphSafetyLimit("Coordinate/side ratio exceeds geometric precision budget; rescale coordinates explicitly.")
    if int(shapely.get_num_coordinates(window)) > config.max_vertices:
        raise GraphSafetyLimit("ROI vertex budget exceeded.")
    q0, q1 = math.floor(x0 / side) - 1, math.ceil(x1 / side) + 1
    if kind == "hex":
        q0, q1 = math.floor(x0 / (1.5 * side)) - 1, math.ceil(x1 / (1.5 * side)) + 1
    height = side if kind == "square" else math.sqrt(3) * side
    # Bound rectangle candidates before entering either index loop.
    upper = (q1 - q0 + 1) * (math.ceil((y1 - y0) / height) + 5)
    if upper > config.max_candidates:
        raise GraphSafetyLimit("Grid candidate budget exceeded; increase the side length or use a smaller ROI.")
    rows: list[dict[str, Any]] = []
    geometries: list[BaseGeometry] = []
    vertices = 0
    for q in range(q0, q1 + 1):
        check_cancel(cancel_event, None)
        offset = q / 2 if kind == "hex" else 0
        r0, r1 = math.floor(y0 / height - offset) - 1, math.ceil(y1 / height - offset) + 1
        for r in range(r0, r1 + 1):
            if (r - r0) % 128 == 0:
                check_cancel(cancel_event, None)
            if kind == "square":
                raw = box(q * side, r * side, (q + 1) * side, (r + 1) * side)
                cx, cy = (q + .5) * side, (r + .5) * side
            else:
                raw = Polygon([((3 * q + dx) * side / 2, (2 * r + q + dy) * height / 2)
                    for dx, dy in ((2, 0), (1, 1), (-1, 1), (-2, 0), (-1, -1), (1, -1))])
                cx, cy = 3 * q * side / 2, (2 * r + q) * height / 2
            clipped = raw.intersection(window)
            if clipped.area <= 0:
                continue
            vertices += int(shapely.get_num_coordinates(clipped))
            if len(rows) >= config.max_grids or vertices > config.max_vertices:
                raise GraphSafetyLimit("Valid grid/render vertex budget exceeded; no truncated result is returned.")
            rows.append({"grid_id": len(rows), "q": q, "r": r, "center_x": cx, "center_y": cy,
                "clipped_area": clipped.area, "nominal_area": raw.area, "partial": not window.covers(raw)})
            geometries.append(clipped)
        if progress:
            progress(10 + int(35 * (q - q0 + 1) / (q1 - q0 + 1)), "Clipping observation grids")
    if not rows:
        raise ValueError("No positive-area grid intersects the window.")
    return tuple(geometries), pd.DataFrame(rows)


def assign_grid_cells(geometries: tuple[BaseGeometry, ...], xy: np.ndarray, *, cancel_event: Event | None = None) -> np.ndarray:
    """Minimum valid grid ID owns any covered shared edge/vertex, exactly once."""
    tree = STRtree(geometries)
    owners = np.full(len(xy), len(geometries), dtype=np.int64)
    for start in range(0, len(xy), 8192):
        check_cancel(cancel_event, None)
        hits = tree.query(shapely.points(xy[start:start + 8192]), predicate="covered_by")
        np.minimum.at(owners, start + hits[0], hits[1])
    if np.any(owners == len(geometries)):
        raise ValueError("An in-window cell has no positive-area grid owner; geometric precision is insufficient. No cell was dropped.")
    return owners


def exact_cooccurrence_statistics(counts: np.ndarray, *, cancel_event: Event | None = None) -> tuple[np.ndarray, ...]:
    """T, null mean, population variance, Z. No MC approximation or N×N array."""
    n = np.asarray(counts)
    if (n.ndim != 2 or not np.issubdtype(n.dtype, np.integer) or n.size > 1_000_000
            or (n < 0).any() or n.max(initial=0) > 1_000_000 or int(n.sum()) > 1_000_000):
        raise ValueError("Counts must be a bounded nonnegative integer grid×type array.")
    n = n.astype(np.int64, copy=False)
    totals, occupancy = n.sum(axis=0), n.sum(axis=1)
    total = int(totals.sum())
    observed = n.T @ n
    np.fill_diagonal(observed, (np.diag(observed) - totals) // 2)
    mean, variance = np.zeros(observed.shape), np.zeros(observed.shape)
    z = np.full(observed.shape, np.nan)
    if total < 2:
        return observed, mean, variance, z
    edges = sum(int(m) * (int(m) - 1) // 2 for m in occupancy)
    shared = sum(int(m) * (int(m) - 1) * (int(m) - 2) // 2 for m in occupancy)
    disjoint = edges * (edges - 1) // 2 - shared

    def falling(value: int, k: int) -> int:
        return math.prod(value - i for i in range(k)) if value >= k else 0

    for a in range(len(totals)):
        check_cancel(cancel_event, None)
        for b in range(a + 1):
            na, nb = int(totals[a]), int(totals[b])
            p2 = Fraction(falling(na, 2) if a == b else 2 * na * nb, falling(total, 2))
            p3 = Fraction(0) if not shared else Fraction(
                falling(na, 3) if a == b else na * falling(nb, 2) + nb * falling(na, 2), falling(total, 3))
            p4 = Fraction(0) if not disjoint else Fraction(
                falling(na, 4) if a == b else 4 * falling(na, 2) * falling(nb, 2), falling(total, 4))
            mu = edges * p2
            var = edges * p2 + 2 * shared * p3 + 2 * disjoint * p4 - mu * mu
            if var < 0:
                raise ArithmeticError("Negative exact null variance; result rejected.")
            mean[a, b] = mean[b, a] = float(mu)
            variance[a, b] = variance[b, a] = float(var)
            if var:
                z[a, b] = z[b, a] = float(Fraction(int(observed[a, b])) - mu) / math.sqrt(float(var))
            elif Fraction(int(observed[a, b])) != mu:
                raise ArithmeticError("Observed statistic violates a constant null distribution.")
    return observed, mean, variance, z


def run_grid_cooccurrence(dataset: SpatialDataset, config: GridCooccurrenceConfig, *,
                          cancel_event: Event | None = None, progress: Progress | None = None) -> GridCooccurrenceResult:
    check_cancel(cancel_event, None)
    if (config.grid_shape not in {"square", "hex"} or isinstance(config.side_length, bool)
            or not np.isfinite(config.side_length) or config.side_length <= 0):
        raise ValueError("Choose square/hex and a finite positive side length.")
    if not np.isfinite(config.point_size) or not 0 < config.point_size <= 1000:
        raise ValueError("Point area must be in (0,1000] pt².")
    for name in ("max_cells", "max_types", "max_grids", "max_candidates", "max_vertices", "max_count_entries", "max_display_cells"):
        require_positive_integer(getattr(config, name), name)
    cells = _sample_cells(dataset, config)
    window, provenance = _window(dataset, config, cells)
    available = set(cells.cell_type.dropna())
    if config.selected_types is not None and (not isinstance(config.selected_types, tuple)
            or any(not isinstance(t, str) for t in config.selected_types)):
        raise ValueError("selected_types must be None or a tuple of unique CellType strings.")
    types = tuple(sorted(available if config.selected_types is None else config.selected_types))
    if not types or len(set(types)) != len(types) or not set(types) <= available or any(not isinstance(t, str) for t in types):
        raise ValueError("Select a nonempty unique set of CellTypes present in the selected Sample.")
    if len(types) > min(config.max_types, 64):
        raise GraphSafetyLimit("CellType budget exceeded (at most 64); select fewer types.")
    geometries, grids = build_clipped_grid(window, config, cancel_event=cancel_event, progress=progress)
    if len(grids) * len(types) > config.max_count_entries:
        raise GraphSafetyLimit("Grid×type count-table budget exceeded before allocation.")
    xy = cells[["x", "y"]].to_numpy()
    finite = np.isfinite(xy).all(axis=1)
    in_window = np.zeros(len(cells), dtype=bool)
    for start in range(0, len(cells), 8192):
        check_cancel(cancel_event, None)
        stop = min(start + 8192, len(cells))
        valid = np.flatnonzero(finite[start:stop]) + start
        in_window[valid] = shapely.covers(window, shapely.points(xy[valid]))
    keep = in_window & cells.cell_type.isin(types).to_numpy()
    included = cells.loc[keep].copy().reset_index(drop=True)
    owners = assign_grid_cells(geometries, included[["x", "y"]].to_numpy(), cancel_event=cancel_event)
    included["grid_id"] = owners
    codes = pd.Categorical(included.cell_type, categories=types).codes.astype(np.int64)
    counts = np.bincount(owners * len(types) + codes, minlength=len(grids) * len(types)).reshape(len(grids), len(types))
    grids["total_cells"] = counts.sum(axis=1)
    for i in range(len(types)):
        grids[f"count_{i}"] = counts[:, i]
    dominant = np.argmax(counts, axis=1)
    grids["dominant_cell_type"] = [types[i] if total else "" for i, total in zip(dominant, grids.total_cells, strict=True)]
    if progress:
        progress(65, "Computing exact random-label null moments")
    observed, mean, variance, z = exact_cooccurrence_statistics(counts, cancel_event=cancel_event)
    records = []
    for a, type_a in enumerate(types):
        for b in range(a + 1):
            records.append({"type_a": type_a, "type_b": types[b], "observed_T": int(observed[a, b]),
                "null_mean": mean[a, b], "null_variance": variance[a, b], "null_population_sd": math.sqrt(variance[a, b]),
                "z_score": z[a, b], "defined": bool(np.isfinite(z[a, b])),
                "undefined_reason": "" if np.isfinite(z[a, b]) else
                    "insufficient_cells" if len(included) < 2 else "zero_null_variance"})
    spatial_metadata = dataset.metadata.get("spatial_metadata", {})
    parameters = {"analysis": "grid_cooccurrence", "algorithm_version": VERSION,
        "score_name": "Cooccurrence Z (exact random-label null moments)",
        "null_model": "uniform global permutation of selected CellType labels at fixed in-window cell positions",
        "moment_method": "analytic exact rational indicator expansion", "variance_definition": "population variance (ddof=0)",
        "monte_carlo_permutations": 0, "random_seed": None,
        "pair_counting": "unordered within-grid pairs; cross n_a*n_b; self n_a*(n_a-1)/2, excludes cell self-pairs",
        "interpretation": "Descriptive only, not Pearson, p-value, FDR, significance, attraction or repulsion; "
                          "global-label null may confound tissue nonstationarity.",
        "sample_id": str(cells.sample_id.iloc[0]), "cell_type_column": config.cell_type_column, "types": list(types),
        "coordinate_unit": dataset.coordinate_unit, "grid_shape": config.grid_shape, "side_length": config.side_length,
        "grid_origin": [0., 0.], "hex_orientation": "flat-top; side = center-to-vertex radius",
        "grid_assignment": "covers clipped positive-area cells; minimum (q,r)-ordered valid grid_id wins ties",
        "valid_grid_policy": "all positive-area W intersections, including empty observed cells; no outside-window cells",
        "count_columns": {t: f"count_{i}" for i, t in enumerate(types)},
        "grid_fill": "dominant selected CellType, lexicographic tie break; empty neutral",
        "cell_id_source": dataset.field_mapping.get("cell_id", "original positional row_key fallback"),
        "n_input_sample_cells": len(cells), "n_included_cells": len(included), "n_grids": len(grids),
        "n_empty_grids": int(grids.total_cells.eq(0).sum()), "excluded_nonfinite_xy": int((~finite).sum()),
        "excluded_missing_type": int(cells.cell_type.isna().sum()), "excluded_outside_window_finite": int((finite & ~in_window).sum()),
        "display": {"point_size": config.point_size, "max_display_cells": config.max_display_cells,
            "sampling": "deterministic evenly spaced canonical CellID rows; statistics/CSV never sampled"},
        "y_axis_direction": spatial_metadata.get("y_axis_direction", "up") if isinstance(spatial_metadata, dict) else "up",
        "safety_limits": {k: v for k, v in asdict(config).items() if k.startswith("max_")}, **provenance}
    parameters["input_fingerprint"] = grid_input_fingerprint(dataset, config)
    warnings = [str(parameters["interpretation"])]
    if provenance["window_source"] == "sample_bbox_proxy":
        warnings.append("Window is an all-finite-cell Sample bbox proxy, not a confirmed Tissue extent.")
    if not finite.all() or cells.cell_type.isna().any():
        warnings.append("Non-finite XY / missing CellType excluded; counts are recorded in parameters.")
    if len(types) < 2:
        warnings.append("Only one selected type: no off-diagonal matrix entries; constant null variance is undefined, not zero Z.")
    check_cancel(cancel_event, None)
    if progress:
        progress(90, "Grid cooccurrence statistics complete")
    return GridCooccurrenceResult(config, types, window, geometries, grids, included, pd.DataFrame(records),
        pd.DataFrame(z, index=pd.Index(types, name="CellType"), columns=types), parameters, warnings)
