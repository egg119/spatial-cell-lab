"""M5B B: local heterotypic pair mixing under component-fixed random labels.

Incrementally promotes verified PoC operators; never imports dev_tools. Pair
radius is inclusive, unlike the separately retained Ripley estimator.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
import shapely
from scipy.fft import next_fast_len
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, box
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.analysis.cell_graph import Progress, check_cancel, require_positive_integer
from spatial_protein_app.analysis.grid_cooccurrence import _sample_cells, _window
from spatial_protein_app.models.cell_graph_results import GraphSafetyLimit
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.grid_cooccurrence_results import GridCooccurrenceConfig
from spatial_protein_app.models.local_association_results import LocalAssociationConfig, LocalAssociationResult

VERSION = "local-pair-component-random-label-log2-v1"


def prepare_local_input(dataset: SpatialDataset, config: LocalAssociationConfig) -> tuple[pd.DataFrame, BaseGeometry, dict[str, Any]]:
    """Narrow adapter to the accepted Sample/identity/window policy (not its Z)."""
    bridge = GridCooccurrenceConfig(sample_id=config.sample_id, cell_type_column=config.cell_type_column,
        max_cells=config.max_cells, observation_roi=config.observation_roi, roi_sample_id=config.roi_sample_id)
    cells = _sample_cells(dataset, bridge)
    window, provenance = _window(dataset, bridge, cells)
    return cells, window, provenance


def local_input_fingerprint(dataset: SpatialDataset, config: LocalAssociationConfig) -> str:
    cells, window, provenance = prepare_local_input(dataset, config)
    parameters = {k: v for k, v in asdict(config).items()
                  if k not in {"observation_roi", "point_size", "max_display_cells", "enhance_contrast"}}
    digest = hashlib.sha256(pd.util.hash_pandas_object(cells.drop(columns="row_key"), index=False).to_numpy(dtype="<u8").tobytes())
    digest.update(json.dumps([parameters, provenance, dataset.coordinate_unit, dataset.metadata],
                             sort_keys=True, default=str).encode())
    digest.update(window.wkb)
    return digest.hexdigest()


def _validate(config: LocalAssociationConfig) -> None:
    for name in ("radius", "sigma", "kernel_radius", "grid_step", "point_size", "max_memory_mib"):
        value = getattr(config, name)
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if config.point_size > 1000:
        raise ValueError("Point size must not exceed 1000 pt².")
    if not isinstance(config.type_a, str) or not isinstance(config.type_b, str) or config.type_a == config.type_b:
        raise ValueError("Local pair mixing requires two different CellTypes A and B (2D XY only).")
    if config.epsilon != .5 or config.min_pairs != 3 or config.min_expected != 1:
        raise ValueError("Approved B contract fixes epsilon=0.5, minimum pair support=3 and minimum expected=1.")
    for name in ("max_cells", "max_grid", "max_pairs", "max_kernel", "max_vertices", "max_components", "max_display_cells"):
        require_positive_integer(getattr(config, name), name)


def raster_spec(window: BaseGeometry, config: LocalAssociationConfig) -> dict[str, Any]:
    """Reject before allocation; workspace estimate is not an OS RSS guarantee."""
    _validate(config)
    x0, y0, x1, y1 = window.bounds
    d = config.grid_step
    if max(abs(v) for v in window.bounds) / d > 1e12:
        raise GraphSafetyLimit("Coordinate/grid-step precision budget exceeded; explicitly rescale coordinates.")
    q0, r0 = math.floor(x0 / d), math.floor(y0 / d)
    nx, ny = max(1, math.ceil(x1 / d) - q0), max(1, math.ceil(y1 / d) - r0)
    reach = math.ceil(max(config.radius, config.kernel_radius) / d)
    kernel_cells = (2 * reach + 1) ** 2
    padded = next_fast_len(ny + 2 * reach) * next_fast_len(nx + 2 * reach)
    # Include canonical pair table + export copies, beyond the PoC's pair index array.
    mib = (nx * ny * 8 * 32 + padded * 16 * 8 + config.max_pairs * 128) / 2**20
    if nx * ny > config.max_grid or kernel_cells > config.max_kernel or mib > config.max_memory_mib:
        raise GraphSafetyLimit(f"分配前超出安全限额 / Before allocation: {nx * ny:,} grids, {kernel_cells:,} kernel cells, "
            f"workspace estimate {mib:.1f} MiB. 请手动增大相关性精细度步长 / Increase grid step manually. "
            "No automatic coarsening, sampling or partial result.")
    return {"q0": q0, "r0": r0, "nx": nx, "ny": ny, "cells": nx * ny,
            "largest_kernel_cells": kernel_cells, "workspace_upper_estimate_mib": mib}


def gaussian_kernel(config: LocalAssociationConfig) -> np.ndarray:
    n = math.ceil(config.kernel_radius / config.grid_step)
    z = np.arange(-n, n + 1, dtype=float)
    d2 = z[:, None] ** 2 + z[None, :] ** 2
    # Unit-equivariant circular support, including exactly-on-boundary lattice offsets.
    return np.asarray((d2 <= np.nextafter((config.kernel_radius / config.grid_step) ** 2, np.inf))
                      * np.exp(-d2 / (2 * (config.sigma / config.grid_step) ** 2)))


def _convolve(values: np.ndarray, weights: np.ndarray, cancel: Event | None) -> np.ndarray:
    check_cancel(cancel, None)
    out = fftconvolve(values, weights, mode="same")
    out[np.abs(out) < np.finfo(float).eps * np.abs(values).sum() * 32] = 0.
    check_cancel(cancel, None)
    return np.asarray(out)


def _component_grid(component: BaseGeometry, spec: dict[str, Any], d: float,
                    cancel: Event | None) -> tuple[np.ndarray, np.ndarray]:
    shape = spec["ny"], spec["nx"]
    area, center = np.zeros(shape), np.zeros(shape, bool)
    rectangular = component.equals(box(*component.bounds))
    for start in range(0, spec["cells"], 2048):
        check_cancel(cancel, None)
        ids = np.arange(start, min(start + 2048, spec["cells"]))
        rows, cols = np.divmod(ids, spec["nx"])
        x, y = (cols + spec["q0"]) * d, (rows + spec["r0"]) * d
        if rectangular:
            x0, y0, x1, y1 = component.bounds
            a = np.maximum(0, np.minimum(x + d, x1) - np.maximum(x, x0)) * np.maximum(0, np.minimum(y + d, y1) - np.maximum(y, y0))
        else:
            a = shapely.area(shapely.intersection(shapely.box(x, y, x + d, y + d), component))
        area.flat[ids] = a
        center.flat[ids] = shapely.covers(component, shapely.points(x + d / 2, y + d / 2))
    if not np.isclose(area.sum(), component.area, rtol=1e-10, atol=1e-8):
        raise ArithmeticError("Clipped raster area is not conserved; no result is valid.")
    return area, center


def _histogram(xy: np.ndarray, spec: dict[str, Any], d: float, area: np.ndarray) -> np.ndarray:
    cols = np.minimum(np.floor(xy[:, 0] / d).astype(int) - spec["q0"], spec["nx"] - 1)
    rows = np.minimum(np.floor(xy[:, 1] / d).astype(int) - spec["r0"], spec["ny"] - 1)
    if np.any(cols < 0) or np.any(rows < 0):
        raise ArithmeticError("Input outside raster bounds.")
    indices = rows * spec["nx"] + cols
    # covers includes exact boundaries: deposit once into a positive-area owner.
    for i in np.flatnonzero(area.ravel()[indices] == 0):
        row, col = divmod(int(indices[i]), spec["nx"])
        owners = []
        for rr in range(max(0, row - 1), min(spec["ny"], row + 2)):
            for cc in range(max(0, col - 1), min(spec["nx"], col + 2)):
                left, bottom = (cc + spec["q0"]) * d, (rr + spec["r0"]) * d
                if area[rr, cc] > 0 and left <= xy[i, 0] <= left + d and bottom <= xy[i, 1] <= bottom + d:
                    owners.append(rr * spec["nx"] + cc)
        if not owners:
            raise ValueError("Covered boundary point has no positive-area grid owner; no point was silently dropped.")
        indices[i] = min(owners)
    return np.bincount(indices, minlength=spec["cells"]).reshape(spec["ny"], spec["nx"])


def visible_pairs(xy: np.ndarray, component: BaseGeometry, config: LocalAssociationConfig,
                  cancel: Event | None = None) -> tuple[np.ndarray, int]:
    check_cancel(cancel, None)
    tree = cKDTree(xy)
    count = (int(tree.count_neighbors(tree, config.radius)) - len(xy)) // 2
    if count > config.max_pairs:
        raise GraphSafetyLimit(f"Candidate pair budget exceeded before allocation: {count:,}>{config.max_pairs:,}.")
    check_cancel(cancel, None)
    pairs = tree.query_pairs(config.radius, output_type="ndarray")
    keep = np.ones(len(pairs), bool)
    for start in range(0, len(pairs), 4096):
        check_cancel(cancel, None)
        endpoints = xy[pairs[start:start + 4096]]
        different = np.any(endpoints[:, 0] != endpoints[:, 1], axis=1)
        visible = np.ones(len(endpoints), bool)
        visible[different] = shapely.covers(component, shapely.linestrings(endpoints[different]))
        keep[start:start + 4096] = visible
    return pairs[keep], count - int(keep.sum())


def run_local_association(dataset: SpatialDataset, config: LocalAssociationConfig, *, cancel_event: Event | None = None,
                          progress: Progress | None = None) -> LocalAssociationResult:
    check_cancel(cancel_event, None)
    _validate(config)
    all_cells, window, provenance = prepare_local_input(dataset, config)
    parts = list(window.geoms) if isinstance(window, MultiPolygon) else [window]
    if len(parts) > config.max_components or int(shapely.get_num_coordinates(window)) > config.max_vertices:
        raise GraphSafetyLimit("ROI component/vertex safety limit exceeded; no truncated result.")
    spec = raster_spec(window, config)
    if len(parts) * spec["cells"] > 8_000_000:
        raise GraphSafetyLimit("Component × grid work budget exceeded; use a matched smaller ROI or manually adjust step.")
    xy = all_cells[["x", "y"]].to_numpy()
    finite = np.isfinite(xy).all(axis=1)
    in_w = np.zeros(len(xy), bool)
    in_w[finite] = shapely.covers(window, shapely.points(xy[finite]))
    cells = all_cells.loc[in_w & all_cells.cell_type.isin([config.type_a, config.type_b])].copy().reset_index(drop=True)
    cells["cell_index"], cells["component_id"] = np.arange(len(cells)), -1
    points_geometry = shapely.points(cells[["x", "y"]].to_numpy())
    for index, component in enumerate(parts):
        chosen = cells.component_id.eq(-1).to_numpy() & shapely.covers(component, points_geometry)
        cells.loc[chosen, "component_id"] = index
    if cells.component_id.eq(-1).any():
        raise ArithmeticError("Covered cell has no component owner.")
    shape = spec["ny"], spec["nx"]
    score = np.full(shape, np.nan)
    reason = np.full(shape, "outside_window", dtype="U40")
    owner = np.full(shape, -1, dtype=np.int64)
    details = {key: np.zeros(shape) for key in ("clipped_area", "weighted_total_pairs", "observed_pairs", "expected_pairs", "pair_support")}
    gaussian = gaussian_kernel(config)
    # Raw support counts ALL offsets inside H, even if very small S makes
    # Gaussian tails underflow. H and S have distinct scientific meanings.
    offsets = np.arange(-(gaussian.shape[0] // 2), gaussian.shape[0] // 2 + 1, dtype=float)
    support = ((offsets[:, None] ** 2 + offsets[None, :] ** 2)
               <= np.nextafter((config.kernel_radius / config.grid_step) ** 2, np.inf)).astype(float)
    records, edge_frames = [], []
    total_edges = 0
    if progress:
        progress(10, "Observation window validated; computing visible pairs and local mixing")
    for index, component in enumerate(parts):
        check_cancel(cancel_event, None)
        if progress:
            progress(10 + int(80 * index / len(parts)), f"Local association: component {index + 1}/{len(parts)}")
        area, center = _component_grid(component, spec, config.grid_step, cancel_event)
        center &= owner == -1
        owner[center] = index
        details["clipped_area"] += area
        selected = cells.loc[cells.component_id.eq(index)]
        points = selected[["x", "y"]].to_numpy()
        labels = selected.cell_type.eq(config.type_b).to_numpy()
        na, nb, n = int((~labels).sum()), int(labels.sum()), len(points)
        record: dict[str, Any] = {"component_id": index, "n_a": na, "n_b": nb, "edges": 0,
            "heterotypic_edges": 0, "blocked_by_holes_or_concavity": 0, "random_label_cross_probability": 0.,
            "area": float(component.area), "pair_computation_status": "computed"}
        if not na or not nb:
            reason[center] = "no_A_or_no_B_in_component"
            record.update(edges=None, blocked_by_holes_or_concavity=None,
                          pair_computation_status="not_computed_missing_A_or_B")
            details["weighted_total_pairs"][center] = np.nan
            details["pair_support"][center] = np.nan
            records.append(record)
            continue
        pairs, blocked = visible_pairs(points, component, config, cancel_event)
        total_edges += len(pairs)
        if total_edges > config.max_pairs:
            raise GraphSafetyLimit("Total multi-component pair budget exceeded; no partial result is valid.")
        midpoint = points[pairs].mean(axis=1)
        hetero = labels[pairs[:, 0]] != labels[pairs[:, 1]]
        edges = _histogram(midpoint, spec, config.grid_step, area)
        ab = _histogram(midpoint[hetero], spec, config.grid_step, area)
        total, observed = _convolve(edges, gaussian, cancel_event), _convolve(ab, gaussian, cancel_event)
        raw_support = np.rint(_convolve(edges, support, cancel_event))
        probability = 2 * na * nb / (n * (n - 1))
        expected = probability * total
        valid = center & (raw_support >= config.min_pairs) & (expected > 0) & (expected >= config.min_expected)
        score[valid] = np.log2((observed[valid] + config.epsilon) / (expected[valid] + config.epsilon))
        reason[center] = np.where(expected[center] <= 0, "zero_expected_pairs",
            np.where(raw_support[center] < config.min_pairs, "insufficient_pair_support",
                     np.where(expected[center] < config.min_expected, "low_expected_pairs", "defined")))
        for key, values in (("weighted_total_pairs", total), ("observed_pairs", observed),
                            ("expected_pairs", expected), ("pair_support", raw_support)):
            details[key][center] = values[center]
        source_indices = selected.cell_index.to_numpy()
        edge_frames.append(pd.DataFrame({"component_id": index, "source_index": source_indices[pairs[:, 0]],
            "target_index": source_indices[pairs[:, 1]], "distance": np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1),
            "midpoint_x": midpoint[:, 0], "midpoint_y": midpoint[:, 1], "heterotypic": hetero}))
        record.update(edges=len(pairs), heterotypic_edges=int(hetero.sum()), blocked_by_holes_or_concavity=blocked,
                      random_label_cross_probability=probability)
        records.append(record)
    rows, cols = np.indices(shape)
    grid = pd.DataFrame({"grid_index": np.arange(spec["cells"]), "x": ((cols + spec["q0"] + .5) * config.grid_step).ravel(),
        "y": ((rows + spec["r0"] + .5) * config.grid_step).ravel(), "component_id": owner.ravel(),
        "score_log2": score.ravel(), "reason": reason.ravel(), **{k: v.ravel() for k, v in details.items()}})
    pairs_table = pd.concat(edge_frames, ignore_index=True) if edge_frames else pd.DataFrame(columns=[
        "component_id", "source_index", "target_index", "distance", "midpoint_x", "midpoint_y", "heterotypic"])
    warnings = ["Descriptive label mixing only; not Pearson, Z, p/FDR or evidence of biological attraction/repulsion.",
                "Gaussian smoothing may bridge hole banks within one connected component; not a geodesic/barrier kernel."]
    if provenance["window_source"] == "sample_bbox_proxy":
        warnings.append("W is the all-Sample finite-cell bbox proxy, not a measured tissue boundary.")
    defined = int(np.isfinite(score).sum())
    covered = int((owner >= 0).sum())
    if defined < covered:
        warnings.append(f"Defined {defined:,}/{covered:,} in-window centers; low support remains N/A. R/S change the scientific scale.")
    parameters = {k: v for k, v in asdict(config).items() if k != "observation_roi"}
    parameters.update(provenance)
    parameters.update({"method": "local_pair_mixing", "algorithm_version": VERSION, "dimensions": "2d",
        "coordinate_unit": dataset.coordinate_unit, "sample_id": str(all_cells.sample_id.iloc[0]),
        "input_fingerprint": local_input_fingerprint(dataset, config), "grid": spec,
        "n_sample_input": len(all_cells), "n_selected_in_W": len(cells), "n_pairs": total_edges,
        "excluded_nonfinite_xy": int((~finite).sum()), "excluded_missing_type": int(all_cells.cell_type.isna().sum()),
        "n_defined_centers": defined, "n_in_window_centers": covered,
        "pair_condition": "unique unordered i<j; distance <= R; entire segment covered by the same W component",
        "null_model": "uniform A/B label permutation within each W component; fixed positions/edges and component nA/nB",
        "score_definition": "log2((O+0.5)/(E+0.5)); E=2*nA*nB/[N*(N-1)]*T; peak-one Gaussian midpoint weights",
        "support_policy": "at least 3 raw edges in kernel support and E>=1; E=0 or missing A/B remains NaN",
        "kernel_definition": "exp(-d²/(2*S²)); distance<=H; Euclidean, independent per W component",
        "raster_policy": "origin=(0,0); midpoint deposition and output centers at actual grid_step; exact clipped areas",
        "component_tie_policy": "minimum original component ordinal owns shared boundary cells and centers once",
        "inference": "descriptive only; no p, Z, FDR or proven attraction/repulsion; not the unpublished TR-Spa formula",
        "display": {"point_size": config.point_size, "max_display_cells": config.max_display_cells,
                    "enhance_contrast": config.enhance_contrast},
        "y_axis_direction": str(dataset.metadata.get("y_axis_direction", "up"))})
    check_cancel(cancel_event, None)
    if progress:
        progress(100, "Local pair mixing complete")
    return LocalAssociationResult(config, window, cells, pairs_table, grid, pd.DataFrame(records), parameters, warnings)
