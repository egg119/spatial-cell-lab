"""Finite-width 2D CPCF using per-source visible-annulus correction.

Approved 2026-10-18. Not a derivative of K and not TR-Spa's unknown formula.
Endpoint-only Euclidean pairs may cross holes/islands; no graph or visibility
segment constraint. No statistical significance or random-label null is used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from threading import Event
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.analysis.cell_graph import Progress, check_cancel, require_positive_integer
from spatial_protein_app.analysis.cpcf_geometry import visible_annulus_areas
from spatial_protein_app.analysis.grid_cooccurrence import _sample_cells, _window
from spatial_protein_app.models.cell_graph_results import GraphSafetyLimit
from spatial_protein_app.models.cpcf_results import CPCFConfig, CPCFResult
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.grid_cooccurrence_results import GridCooccurrenceConfig

VERSION = "cpcf-per-centre-visible-annulus-2d-v1"


def cpcf_annuli(config: CPCFConfig) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    for name in ("maximum_distance", "search_step", "width", "max_memory_mib"):
        value = getattr(config, name)
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    types = config.selected_types
    if (not isinstance(types, tuple) or len(types) < 2 or any(not isinstance(t, str) or not t for t in types)
            or len(set(types)) != len(types)):
        raise ValueError("请至少选择两种细胞类型（不同的真实类型）。")
    for name in ("max_cells", "max_panels", "max_radii", "max_query_entries", "max_clipped_annuli",
                 "max_geometry_vertices", "max_window_vertices", "initial_quad", "maximum_quad"):
        require_positive_integer(getattr(config, name), name)
    if not 0 < config.relative_area_error < 1 or not 4 <= config.initial_quad <= config.maximum_quad:
        raise ValueError("Invalid CPCF numerical-geometry settings.")
    if len(types) ** 2 > config.max_panels:
        raise GraphSafetyLimit(f"Requested {len(types) ** 2} CPCF panels exceed {config.max_panels}; no pairs omitted.")
    maximum, step = config.maximum_distance, config.search_step
    if maximum / step > config.max_radii:
        raise GraphSafetyLimit("Too many CPCF radius centers; increase the step explicitly.")
    radii = step * np.arange(1, int(np.floor(maximum / step)) + 1, dtype=float)
    if not len(radii) or radii[-1] < maximum * (1 - 1e-12):
        radii = np.r_[radii, maximum]
    else:
        radii[-1] = maximum
    if len(radii) > config.max_radii:
        raise GraphSafetyLimit("CPCF radius-center budget exceeded including the final short interval.")
    lo, hi = np.maximum(0., radii - config.width / 2), radii + config.width / 2
    with np.errstate(over="ignore", invalid="ignore"):
        areas = np.pi * (hi - lo) * (hi + lo)
    if not np.isfinite(areas).all() or (areas <= 0).any() or (hi <= lo).any():
        raise GraphSafetyLimit("CPCF annulus area/width exceeds floating-point precision.")
    return radii, lo, hi


def prepare_cpcf_input(dataset: SpatialDataset, config: CPCFConfig) -> tuple[pd.DataFrame, BaseGeometry, dict[str, Any]]:
    bridge = GridCooccurrenceConfig(sample_id=config.sample_id, cell_type_column=config.cell_type_column,
        max_cells=config.max_cells, observation_roi=config.observation_roi, roi_sample_id=config.roi_sample_id)
    cells = _sample_cells(dataset, bridge)
    window, provenance = _window(dataset, bridge, cells)
    return cells, window, provenance


def cpcf_input_fingerprint(dataset: SpatialDataset, config: CPCFConfig) -> str:
    cells, window, provenance = prepare_cpcf_input(dataset, config)
    settings = {k: v for k, v in asdict(config).items() if k != "observation_roi"}
    digest = hashlib.sha256(pd.util.hash_pandas_object(cells.drop(columns="row_key"), index=False).to_numpy(dtype="<u8").tobytes())
    digest.update(json.dumps([settings, provenance, dataset.coordinate_unit, dataset.metadata],
                             sort_keys=True, default=str).encode())
    digest.update(window.wkb)
    return digest.hexdigest()


def run_cpcf(dataset: SpatialDataset, config: CPCFConfig, *, cancel_event: Event | None = None,
             progress: Progress | None = None) -> CPCFResult:
    check_cancel(cancel_event, None)
    started = perf_counter()
    radii, lo, hi = cpcf_annuli(config)
    cells, window, provenance = prepare_cpcf_input(dataset, config)
    if int(shapely.get_num_coordinates(window)) > config.max_window_vertices:
        raise GraphSafetyLimit("CPCF observation-window vertex budget exceeded.")
    if max(abs(v) for v in window.bounds) / min(config.search_step, config.width, config.maximum_distance) > 1e12:
        raise GraphSafetyLimit("CPCF coordinate/scale precision budget exceeded; explicitly rescale input.")
    xy_all = cells[["x", "y"]].to_numpy(dtype=float)
    finite = np.isfinite(xy_all).all(axis=1)
    cells = cells.loc[finite & cells.cell_type.isin(config.selected_types)].copy()
    cells = cells.loc[shapely.covers(window, shapely.points(cells[["x", "y"]].to_numpy(dtype=float)))].reset_index(drop=True)
    missing = set(config.selected_types) - set(cells.cell_type)
    if missing:
        raise ValueError("Selected CellType has no finite cells in W: " + repr(sorted(missing)))
    n, nt, nr = len(cells), len(config.selected_types), len(radii)
    estimated_mib = (n * nr * 64 + n * 256 + nt * nt * nr * 1024) / 2**20
    if n * nt * nr > config.max_query_entries or estimated_mib > config.max_memory_mib:
        raise GraphSafetyLimit("CPCF cell×type×radius work/workspace budget exceeded before allocation; "
                               "reduce types/cells or increase the step. Statistics are never sampled.")
    xy = cells[["x", "y"]].to_numpy(dtype=float)
    fingerprint = cpcf_input_fingerprint(dataset, config)
    if progress:
        progress(10, "CPCF: input validated; per-centre visible-area correction")
    geometry_start = perf_counter()
    area, geometry = visible_annulus_areas(xy, window, lo, hi, config, cancel_event=cancel_event, progress=progress)
    geometry_seconds = perf_counter() - geometry_start
    labels = cells.cell_type.to_numpy()
    records: list[dict[str, Any]] = []
    counts = np.zeros((n, nr), dtype=np.int64)
    for target_index, target in enumerate(config.selected_types):
        check_cancel(cancel_event, None)
        tree = cKDTree(xy[labels == target])
        for k, (left, right) in enumerate(zip(lo, hi, strict=True)):
            for start in range(0, n, 512):
                check_cancel(cancel_event, None)
                chunk = xy[start:start + 512]
                high = tree.query_ball_point(chunk, np.nextafter(right, -np.inf), return_length=True)
                low = tree.query_ball_point(chunk, np.nextafter(left, -np.inf), return_length=True) if left > 0 else 0
                counts[start:start + len(chunk), k] = high - low
            if left == 0:
                counts[labels == target, k] -= 1  # Identity only; other IDs at identical XY remain pairs.
        for source_index, source in enumerate(config.selected_types):
            selected = labels == source
            n_source, n_target = int(selected.sum()), int((labels == target).sum())
            target_pool = n_target - int(source == target)
            for k, radius in enumerate(radii):
                eligible = selected & (area[:, k] > 0)
                effective = int(eligible.sum())
                numerator = float(np.sum(counts[eligible, k] / area[eligible, k]))
                denominator = effective * target_pool / window.area
                reason = "insufficient_target_pool" if target_pool <= 0 else "no_eligible_centres" if effective == 0 else "defined"
                records.append({"pair_index": source_index * nt + target_index, "source_type": source, "target_type": target,
                    "r": float(radius), "lower_inclusive": float(lo[k]), "upper_exclusive": float(hi[k]),
                    "n_source": n_source, "n_target": n_target, "target_pool": target_pool, "eligible_centres": effective,
                    "observed_ordered_pairs": int(counts[eligible, k].sum()), "total_visible_area": float(area[eligible, k].sum()),
                    "sum_count_per_area": numerator, "denominator": denominator,
                    "g": numerator / denominator if reason == "defined" else np.nan, "reason": reason})
        if progress:
            progress(60 + int(35 * (target_index + 1) / nt), f"CPCF: target {target_index + 1}/{nt}; all source types")
    curves = pd.DataFrame(records).sort_values(["pair_index", "r"], kind="stable").reset_index(drop=True)
    pairs = pd.DataFrame([{"pair_index": i * nt + j, "source_type": a, "target_type": b, "is_self": a == b}
                          for i, a in enumerate(config.selected_types) for j, b in enumerate(config.selected_types)])
    warnings = []
    if provenance["window_source"] == "sample_bbox_proxy":
        warnings.append("W uses the all-Sample finite-cell bbox proxy, not an observed tissue boundary.")
    if curves.reason.ne("defined").any():
        warnings.append("Some annuli are undefined (N/A), not zero; see the reason column.")
    parameters = {k: v for k, v in asdict(config).items() if k != "observation_roi"} | provenance | geometry | {
        "algorithm_version": VERSION, "method": "cpcf", "dimensions": "2d", "sample_id": str(cells.sample_id.iloc[0]),
        "selected_types": list(config.selected_types), "pairs": pairs.to_dict(orient="records"), "pair_count": nt * nt,
        "pair_order": "row-major source × target, directed labels including Self", "radii": radii.tolist(),
        "annulus": "[max(0,r-width/2), r+width/2)", "maximum_policy": "largest radius CENTER; outer edge may exceed maximum",
        "maximum_pair_distance_exclusive": float(hi[-1]), "edge_correction": "per-centre visible annulus area",
        "estimator": "sum_i(count_i / visible_area_i) / (eligible_sources * (n_target - is_self) / area(W))",
        "self_exclusion": "same CellID only; distinct IDs with coincident XY retained",
        "pair_visibility": "Euclidean distance, endpoints in W; segments need not stay inside W",
        "null_reference": "homogeneous independent locations/CSR; fixed-count intensity plug-in; descriptive, not significance",
        "numerical_area_bound": "certified relative midpoint error <= relative_area_error; not statistical confidence",
        "coordinate_unit": dataset.coordinate_unit, "input_fingerprint": fingerprint, "n_selected_in_W": n,
        "estimated_workspace_mib": estimated_mib, "geometry_seconds": geometry_seconds,
        "elapsed_seconds": perf_counter() - started,
        "display_layout": {"rows": nt, "columns": nt, "pagination": False, "y_limits": [0, 7]}, "export_pairs": "all"}
    check_cancel(cancel_event, None)
    if progress:
        progress(100, "CPCF: all requested pairs complete")
    return CPCFResult(config, window, cells, pairs, curves, parameters, warnings)
