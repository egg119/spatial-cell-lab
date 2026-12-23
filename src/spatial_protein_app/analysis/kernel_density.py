"""Direct 2D Gaussian point intensity with visible-kernel-mass correction.

Approved M6B: pooled isotropic Scott-scaled physical h, independent grid step.
No histogram smoothing, FFT, cut-off, point subsampling or radius-count reuse.
Polygon Gaussian mass uses Green's theorem and verified Gauss quadrature.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
import shapely
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.special import ndtr
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from spatial_protein_app.analysis.cell_graph import Progress, check_cancel, require_positive_integer
from spatial_protein_app.analysis.grid_cooccurrence import _sample_cells, _window
from spatial_protein_app.models.cell_graph_results import GraphSafetyLimit
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.grid_cooccurrence_results import GridCooccurrenceConfig
from spatial_protein_app.models.kernel_density_results import KernelDensityConfig, KernelDensityResult

VERSION = "gaussian-point-intensity-pooled-scott-visible-mass-v1"


def prepare_kernel_density(dataset: SpatialDataset, config: KernelDensityConfig) -> tuple[pd.DataFrame, BaseGeometry, dict[str, Any]]:
    """Reuse validated Sample/identity/ROI rules without modifying their backends."""
    if dataset.coordinate_unit.casefold() not in {"µm", "μm", "um"}:
        raise ValueError("KDE requires calibrated µm coordinates; map/calibrate the input, not pixels or unknown units.")
    if not np.isfinite(config.grid_step) or config.grid_step <= 0:
        raise ValueError("Grid step must be finite and positive (µm); it is not the KDE bandwidth.")
    if (not isinstance(config.selected_types, tuple) or not config.selected_types
            or any(not isinstance(v, str) or not v for v in config.selected_types)
            or len(set(config.selected_types)) != len(config.selected_types)):
        raise ValueError("请至少选择一种细胞类型；类型必须唯一。")
    for key in ("max_cells", "max_types", "max_grid_points", "max_output_rows", "max_kernel_evaluations",
                "max_boundary_evaluations", "max_boundary_nodes"):
        require_positive_integer(getattr(config, key), key)
    if len(config.selected_types) > min(config.max_types, 12):
        raise GraphSafetyLimit("KDE supports at most 12 types per figure; select fewer types (no hidden truncation).")
    if not 0 < config.integration_tolerance <= 1e-6:
        raise ValueError("Gaussian window integration tolerance must be in (0, 1e-6].")
    adapter = GridCooccurrenceConfig(sample_id=config.sample_id, cell_type_column=config.cell_type_column,
        observation_roi=config.observation_roi, roi_sample_id=config.roi_sample_id, max_cells=config.max_cells)
    cells = _sample_cells(dataset, adapter)
    if not set(config.selected_types) <= set(cells.cell_type.dropna()):
        raise ValueError("A selected CellType is absent from the Sample; missing is not an observed zero.")
    geometry, provenance = _window(dataset, adapter, cells)
    finite = np.isfinite(cells[["x", "y"]].to_numpy()).all(axis=1)
    covered = np.zeros(len(cells), dtype=bool)
    covered[finite] = shapely.covers(geometry, shapely.points(cells.loc[finite, ["x", "y"]].to_numpy()))
    provenance.update(input_cells=len(cells), nonfinite_cells=int((~finite).sum()), outside_window_cells=int((finite & ~covered).sum()))
    cells = cells.loc[covered].reset_index(drop=True)
    if len(cells) < 2:
        raise ValueError("KDE pooled bandwidth needs at least two finite Sample cells in W.")
    variance = cells[["x", "y"]].var(ddof=1).to_numpy(dtype=float)
    h = float(np.sqrt(variance.mean()) * len(cells) ** (-1 / 6))
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Degenerate pooled coordinates give zero/nonfinite bandwidth; grid step is not a fallback.")
    provenance.update(sample_id=str(cells.sample_id.iloc[0]), bandwidth=h, pooled_n=len(cells), pooled_variance=variance.tolist())
    return cells, geometry, provenance


def kernel_density_fingerprint(dataset: SpatialDataset, config: KernelDensityConfig) -> str:
    """Include full mapped input (also points outside W), all parameters and geometry."""
    _cells, _window_geometry, provenance = prepare_kernel_density(dataset, config)
    columns = list(dict.fromkeys([*dataset.field_mapping.values(), config.cell_type_column]))
    digest = hashlib.sha256(pd.util.hash_pandas_object(dataset.frame[columns], index=True).to_numpy(dtype="<u8").tobytes())
    parameters = asdict(config)
    parameters.pop("observation_roi")
    geometry = config.observation_roi.geometry if config.observation_roi else None
    tissue = dataset.get_region("tissue")
    digest.update(json.dumps([parameters, provenance, dataset.field_mapping, dataset.coordinate_unit, str(dataset.source_path),
        geometry.wkb_hex if geometry is not None else None,
        tissue.geometry.wkb_hex if tissue else None], sort_keys=True, default=str).encode())
    return digest.hexdigest()


def gaussian_point_intensity(xy: NDArray[np.float64], queries: NDArray[np.float64], h: float,
                             *, cancel_event: Event | None = None) -> NDArray[np.float64]:
    """Exact point sum in bounded 128×2048 tiles; no dense all-pairs allocation."""
    values = np.zeros(len(queries), dtype=float)
    for start in range(0, len(queries), 128):
        check_cancel(cancel_event, None)
        q = queries[start:start + 128]
        part = np.zeros(len(q), dtype=float)
        for offset in range(0, len(xy), 2048):
            check_cancel(cancel_event, None)
            points = xy[offset:offset + 2048]
            dx = (q[:, None, 0] - points[None, :, 0]) / h
            dy = (q[:, None, 1] - points[None, :, 1]) / h
            part += np.exp(-.5 * (dx * dx + dy * dy)).sum(axis=1)
        values[start:start + len(q)] = part / (2 * np.pi * h * h)
    return values


def _boundary_nodes(window: BaseGeometry, h: float, order: int, limit: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """∮ Phi((u−x)/h) phi((v−y)/h)/h dv; signed winding preserves holes."""
    polygons = list(window.geoms) if isinstance(window, MultiPolygon) else [window]
    edges: list[tuple[NDArray[np.float64], NDArray[np.float64], int]] = []
    total = 0
    for polygon in polygons:
        if not isinstance(polygon, Polygon):
            raise ValueError("Gaussian window must be polygonal.")
        oriented = orient(polygon, sign=1)
        for ring in (oriented.exterior, *oriented.interiors):
            coords = np.asarray(ring.coords, dtype=float)[:, :2]
            for a, b in zip(coords[:-1], coords[1:], strict=True):
                if b[1] == a[1]:
                    continue  # Horizontal edges have exactly zero dv.
                length = float(np.linalg.norm(b - a)) / h
                if not np.isfinite(length) or length * order > limit:
                    raise GraphSafetyLimit("KDE boundary integration node budget exceeded; check ROI geometry.")
                pieces = max(1, int(np.ceil(length)))
                total += pieces * order
                if total > limit:
                    raise GraphSafetyLimit("KDE boundary integration node budget exceeded; simplify invalid/overcomplex input.")
                edges.append((a, b, pieces))
    z, weights = leggauss(order)
    nodes, signed = [], []
    for a, b, pieces in edges:
        t = ((np.arange(pieces)[:, None] + (z + 1) / 2) / pieces).ravel()
        nodes.append(a + t[:, None] * (b - a))
        signed.append(np.tile(weights, pieces) * ((b[1] - a[1]) / (2 * pieces)))
    return np.concatenate(nodes), np.concatenate(signed)


def gaussian_window_mass(window: BaseGeometry, queries: NDArray[np.float64], h: float, config: KernelDensityConfig,
                         *, cancel_event: Event | None = None) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Analytic rectangle or converged polygon-boundary quadrature, independent of grid step."""
    check_cancel(cancel_event, None)
    x0, y0, x1, y1 = window.bounds
    if window.equals(box(x0, y0, x1, y1)):
        mass = ((ndtr((x1 - queries[:, 0]) / h) - ndtr((x0 - queries[:, 0]) / h))
                * (ndtr((y1 - queries[:, 1]) / h) - ndtr((y0 - queries[:, 1]) / h)))
        return mass, {"mass_integration": "analytic_rectangle", "mass_absolute_error_estimate": 0.0, "boundary_nodes": 0}
    previous = None
    evaluations = 0
    for order in (8, 16, 32):
        nodes, weights = _boundary_nodes(window, h, order, config.max_boundary_nodes)
        evaluations += len(queries) * len(nodes)
        if evaluations > config.max_boundary_evaluations:
            raise GraphSafetyLimit("KDE ROI integration work budget exceeded; increase grid step manually.")
        mass = np.zeros(len(queries))
        for start in range(0, len(queries), 128):
            q = queries[start:start + 128]
            for offset in range(0, len(nodes), 1024):
                check_cancel(cancel_event, None)
                node, w = nodes[offset:offset + 1024], weights[offset:offset + 1024]
                dx = (node[None, :, 0] - q[:, None, 0]) / h
                dy = (node[None, :, 1] - q[:, None, 1]) / h
                mass[start:start + len(q)] += (ndtr(dx) * np.exp(-.5 * dy * dy) * w).sum(axis=1) / (np.sqrt(2 * np.pi) * h)
        if previous is not None:
            error = float(np.max(np.abs(mass - previous), initial=0))
            if error <= config.integration_tolerance:
                if np.any(mass < -config.integration_tolerance) or np.any(mass > 1 + config.integration_tolerance):
                    raise ValueError("Gaussian ROI integration outside probability bounds; no KDE result stored.")
                return np.clip(mass, 0, 1), {"mass_integration": "Green_boundary_Gauss_Legendre",
                    "mass_absolute_error_estimate": error, "quadrature_order": order, "boundary_nodes": len(nodes)}
        previous = mass
    raise ValueError("Gaussian ROI integration did not converge; no approximate/fake KDE result stored.")


def run_kernel_density(dataset: SpatialDataset, config: KernelDensityConfig, *, cancel_event: Event | None = None,
                       progress: Progress | None = None) -> KernelDensityResult:
    """One Sample, common W/h, full per-type intensity grid with explicit N/A."""
    check_cancel(cancel_event, None)
    fingerprint = kernel_density_fingerprint(dataset, config)
    cells, window, metadata = prepare_kernel_density(dataset, config)
    if progress:
        progress(5, "KDE: preparing shared observation window and physical bandwidth")
    x0, y0, x1, y1 = window.bounds
    if any(span > config.max_grid_points * config.grid_step for span in (x1 - x0, y1 - y0)):
        raise GraphSafetyLimit("KDE grid budget exceeded before allocation; increase grid step manually.")
    shape = np.ceil((np.array([x1 - x0, y1 - y0])) / config.grid_step)
    if (not np.isfinite(shape).all() or np.any(shape > config.max_grid_points)
            or float(shape[0]) * float(shape[1]) > config.max_grid_points):
        raise GraphSafetyLimit("KDE grid budget exceeded before allocation; increase grid step manually.")
    nx, ny = int(shape[0]), int(shape[1])
    if nx * ny * len(config.selected_types) > config.max_output_rows:
        raise GraphSafetyLimit("KDE output table budget exceeded; increase grid step or select fewer types.")
    # Sample at lower-left anchored pixel centres. Last pixel may be partial; mask its centre against W.
    x, y = x0 + (np.arange(nx) + .5) * config.grid_step, y0 + (np.arange(ny) + .5) * config.grid_step
    xx, yy = np.meshgrid(x, y)
    queries = np.column_stack((xx.ravel(), yy.ravel()))
    inside = shapely.covers(window, shapely.points(queries))
    if not inside.any():
        raise ValueError("No grid centres in W; decrease grid step manually.")
    chosen = cells.cell_type.isin(config.selected_types)
    if int(inside.sum()) * int(chosen.sum()) > config.max_kernel_evaluations:
        raise GraphSafetyLimit("KDE direct point-kernel work budget exceeded; increase grid step manually (no sampling).")
    mass_inside, integration = gaussian_window_mass(window, queries[inside], metadata["bandwidth"], config, cancel_event=cancel_event)
    mass = np.full(len(queries), np.nan)
    mass[inside] = mass_inside
    valid = inside & (mass > max(1e-12, 100 * config.integration_tolerance))
    if not valid.any():
        raise ValueError("No grid centres have numerically reliable Gaussian window mass; no KDE result stored.")
    warnings = []
    if metadata["window_source"] == "sample_bbox_proxy":
        warnings.append("W is the all-Sample finite-cell bbox proxy, not a measured tissue boundary.")
    if np.any(inside & ~valid):
        warnings.append(f"{int((inside & ~valid).sum())} in-window grid centres have insufficient Gaussian window mass (N/A).")
    if metadata["nonfinite_cells"]:
        warnings.append(f"Excluded {metadata['nonfinite_cells']} nonfinite XY cells; recorded separately from observed zero.")
    frames, summaries = [], []
    for index, label in enumerate(config.selected_types):
        check_cancel(cancel_event, None)
        xy = cells.loc[cells.cell_type.eq(label), ["x", "y"]].to_numpy(dtype=float)
        intensity = np.full(len(queries), np.nan)
        intensity[valid] = (gaussian_point_intensity(xy, queries[valid], metadata["bandwidth"], cancel_event=cancel_event)
                            / mass[valid] * 1e6)
        if not len(xy):
            warnings.append(f"{label}: N=0 in W; true zero intensity, not missing type.")
        frames.append(pd.DataFrame({"sample_id": metadata["sample_id"], "cell_type": label, "x": queries[:, 0], "y": queries[:, 1],
            "in_window": inside, "defined": valid, "visible_kernel_mass": mass, "kde_intensity": intensity,
            "density_unit": "cells/mm²", "bandwidth_um": metadata["bandwidth"], "grid_step_um": config.grid_step}))
        summaries.append({"sample_id": metadata["sample_id"], "cell_type": label, "n_cells": len(xy),
            "defined_grid_points": int(valid.sum()), "minimum": float(np.nanmin(intensity)), "maximum": float(np.nanmax(intensity)),
            "density_unit": "cells/mm²", "bandwidth_um": metadata["bandwidth"]})
        if progress:
            progress(20 + int(75 * (index + 1) / len(config.selected_types)), f"KDE: {label}")
    check_cancel(cancel_event, None)
    if kernel_density_fingerprint(dataset, config) != fingerprint:
        raise ValueError("Dataset content changed during KDE; no mixed-generation result stored.")
    parameters = asdict(config)
    parameters.pop("observation_roi")
    parameters.update(metadata | integration | {"analysis": "cell_density_kde", "algorithm_version": VERSION,
        "selected_types": list(config.selected_types), "coordinate_unit": dataset.coordinate_unit, "density_unit": "cells/mm²",
        "kernel": "isotropic Gaussian, full support, direct point sum", "bandwidth_strategy": "pooled_sample_isotropic_scott_v1",
        "bandwidth_formula": "sqrt(mean(sample_var_X, sample_var_Y; ddof=1))*N**(-1/6)",
        "normalization": "sum(K_h)/integral_W(K_h), intensity not probability PDF", "self_exclusion": False,
        "boundary_policy": "visible Gaussian kernel mass, Euclidean kernel may cross holes/islands",
        "grid_sampling": "bbox lower-left anchored centres at (i+0.5)*step, no automatic coarsening",
        "grid_shape": [ny, nx], "valid_grid_points": int(valid.sum()), "mass_minimum": float(np.min(mass_inside)),
        "mass_reliability_threshold": max(1e-12, 100 * config.integration_tolerance),
        "kernel_evaluations_estimate": int(inside.sum()) * int(chosen.sum()),
        "cell_counts_in_window": dict(zip(config.selected_types, [row["n_cells"] for row in summaries], strict=True)),
        "grid_step_is_bandwidth": False, "colormap": "white-pink-red-deep-red-continuous-v1",
        "color_scale": "per-type [0, actual maximum]; empty type has degenerate [0,0] scale",
        "input_fingerprint": fingerprint, "legacy_radius_counts_reinterpreted": False})
    if progress:
        progress(100, "KDE complete: independent per-type intensity grids")
    return KernelDensityResult(config, window, cells, config.selected_types, x, y, pd.concat(frames, ignore_index=True),
                               pd.DataFrame(summaries), parameters, warnings)
