"""Certified visible annulus areas promoted from the independently tested PoC.

Inscribed/circumscribed disks bracket exact clipped annuli. This is a numerical
accuracy bound, NOT a statistical confidence interval. Fail closed on limits.
"""

from __future__ import annotations

from threading import Event

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.analysis.cell_graph import Progress, check_cancel
from spatial_protein_app.models.cell_graph_results import GraphSafetyLimit
from spatial_protein_app.models.cpcf_results import CPCFConfig


def visible_annulus_areas(
    xy: NDArray[np.float64], window: BaseGeometry, lo: NDArray[np.float64], hi: NDArray[np.float64],
    config: CPCFConfig, *, cancel_event: Event | None = None, progress: Progress | None = None,
) -> tuple[NDArray[np.float64], dict[str, int]]:
    check_cancel(cancel_event, None)
    points = shapely.points(xy)
    clearance = shapely.distance(points, window.boundary)
    interior = clearance[:, None] >= hi[None, :]
    clipped_count = int((~interior).sum())
    if clipped_count > config.max_clipped_annuli:
        raise GraphSafetyLimit(f"{clipped_count:,} clipped annuli exceed the geometry budget; "
                               "reduce selected cells/radii or use a smaller ROI. No automatic fallback.")
    full = np.pi * (hi - lo) * (hi + lo)
    area = np.broadcast_to(full, (len(xy), len(full))).copy()
    vertices, maximum_used = 0, 0
    window_vertices = int(shapely.get_num_coordinates(window))
    for k, (left, right) in enumerate(zip(lo, hi, strict=True)):
        pending = np.flatnonzero(~interior[:, k])
        q = config.initial_quad
        while len(pending):
            failed: list[int] = []
            for start in range(0, len(pending), 128):
                check_cancel(cancel_event, None)
                ix = pending[start:start + 128]
                pts = points[ix]
                vertices += len(ix) * (4 * q + window_vertices) * (4 if left > 0 else 2)
                if vertices > config.max_geometry_vertices:
                    raise GraphSafetyLimit("CPCF certified-area geometry work exceeds the vertex budget; no partial result.")
                factor = 1 / np.cos(np.pi / (4 * q))
                outer_in = shapely.area(shapely.intersection(window, shapely.buffer(pts, right, quad_segs=q)))
                outer_out = shapely.area(shapely.intersection(window, shapely.buffer(pts, right * factor, quad_segs=q)))
                inner_in, inner_out = np.zeros(len(ix)), np.zeros(len(ix))
                if left > 0:
                    inner_in = shapely.area(shapely.intersection(window, shapely.buffer(pts, left, quad_segs=q)))
                    inner_out = shapely.area(shapely.intersection(window, shapely.buffer(pts, left * factor, quad_segs=q)))
                low = np.maximum(0., outer_in - inner_out)
                high = np.maximum(0., outer_out - inner_in)
                if (not np.isfinite(low).all() or not np.isfinite(high).all()
                        or np.any(high < low - window.area * 1e-12)):
                    raise GraphSafetyLimit("CPCF invalid numeric annulus bracket.")
                high = np.maximum(high, low)
                certified = (high == 0) | ((low > 0) & ((high - low) / 2 <= config.relative_area_error * low))
                area[ix[certified], k] = (low[certified] + high[certified]) / 2
                maximum_used = max(maximum_used, q)
                failed.extend(ix[~certified].tolist())
            pending = np.asarray(failed, dtype=int)
            if len(pending) and q >= config.maximum_quad:
                raise GraphSafetyLimit(f"Cannot certify {len(pending)} visible annuli at radius index {k}; no partial result.")
            q = min(config.maximum_quad, q * 2)
        if progress:
            progress(10 + int(50 * (k + 1) / len(lo)), "CPCF: certified visible annulus areas")
    return area, {"clipped_annuli": clipped_count, "geometry_vertices": vertices, "maximum_quad_used": maximum_used}
