"""Matplotlib polygon paths that preserve interior rings without changing geometry."""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient


def polygon_path(polygon: Polygon) -> Path:
    """Use opposite ring winding so the nonzero fill rule leaves holes unfilled."""

    oriented = orient(polygon, sign=1.0)
    vertices = []
    codes = []
    for ring in (oriented.exterior, *oriented.interiors):
        coordinates = np.asarray(ring.coords, dtype=float)[:, :2]
        ring_codes = np.full(len(coordinates), Path.LINETO, dtype=np.uint8)
        ring_codes[0], ring_codes[-1] = Path.MOVETO, Path.CLOSEPOLY
        vertices.append(coordinates)
        codes.append(ring_codes)
    return Path(np.concatenate(vertices), np.concatenate(codes))
