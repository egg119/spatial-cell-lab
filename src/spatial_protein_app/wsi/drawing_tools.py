"""Geometry for WSI drawing. All input points and distances are in micrometres."""

from __future__ import annotations

from collections.abc import Sequence
from math import copysign
from typing import TypeAlias

from shapely import make_valid
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

XY: TypeAlias = tuple[float, float]


def fixed_area(center: XY, width_um: float, height_um: float | None = None) -> BaseGeometry:
    """Centre a calibrated rectangular ROI, or a high-resolution circular ROI."""
    x,y = center
    if height_um is None:
        return Point(x,y).buffer(width_um/2,quad_segs=256)
    return box(x-width_um/2,y-height_um/2,x+width_um/2,y+height_um/2)


def annotation_arrow(start: XY, end: XY) -> LineString | None:
    return LineString((start,end)) if start != end else None


def clip_annotation(geometry: BaseGeometry, bounds: BaseGeometry) -> BaseGeometry | None:
    """Clip against the physical target extent without creating a synthetic ROI."""
    shape = geometry.intersection(bounds)
    if shape.is_empty:
        return None
    if geometry.area > 0:
        return polygonal(shape)
    if shape.geom_type in ('MultiLineString', 'GeometryCollection'):
        stack = list(shape.geoms)
        lines = []
        while stack:
            item = stack.pop()
            if item.geom_type in ('MultiLineString', 'GeometryCollection'):
                stack.extend(item.geoms)
            elif item.geom_type == 'LineString' and item.is_valid and item.length > 0:
                lines.append(item)
        return max(lines, key=lambda g: g.length, default=None)
    return shape if shape.geom_type == geometry.geom_type else None


def _parts(geometry: BaseGeometry) -> list[BaseGeometry]:
    if geometry.geom_type == 'Polygon':
        return [geometry] if geometry.area > 0 else []
    if geometry.geom_type in ('MultiPolygon','GeometryCollection'):
        return [part for child in geometry.geoms for part in _parts(child)]
    return []


def polygonal(geometry: BaseGeometry) -> BaseGeometry | None:
    """Keep the true polygon components from a repaired outline, dropping lines/points."""
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    parts = _parts(geometry)
    return unary_union(parts) if parts else None


def rectangle(start: XY, end: XY, *, square: bool = False) -> BaseGeometry | None:
    x,y = start
    dx,dy = end[0]-x,end[1]-y
    if square:
        side = max(abs(dx),abs(dy))
        dx,dy = copysign(side,dx),copysign(side,dy)
    return box(x,y,x+dx,y+dy) if dx and dy else None


def ellipse(start: XY, end: XY, *, free_aspect: bool = False) -> BaseGeometry | None:
    """Drag opposite corners of the circle's (or ellipse's) bounding rectangle."""
    bounds = rectangle(start,end,square=not free_aspect)
    if bounds is None:
        return None
    x0,y0,x1,y1 = bounds.bounds
    center = Point((x0+x1)/2,(y0+y1)/2)
    return scale(center.buffer(1,quad_segs=24),(x1-x0)/2,(y1-y0)/2,origin=center)


def polygon_outline(points: Sequence[XY], *, tolerance_um: float = 0.) -> BaseGeometry | None:
    if len(set(points)) < 3:
        return None
    result = polygonal(Polygon(points))
    if result is not None and tolerance_um > 0:
        result = polygonal(result.simplify(tolerance_um,preserve_topology=True))
    return result


def brush_area(points: Sequence[XY], diameter_um: float) -> BaseGeometry | None:
    if not points:
        return None
    stroke = Point(points[0]) if len(set(points)) == 1 else LineString(points)
    return polygonal(stroke.buffer(diameter_um/2,quad_segs=12))


def merge_adjacent(geometries: Sequence[BaseGeometry]) -> BaseGeometry:
    """Require a connected intersection graph, allowing contact at an edge or point."""
    if len(geometries) < 2 or any(g.area <= 0 for g in geometries):
        raise ValueError('请选择至少两个面标注。')
    tree = STRtree(geometries)
    seen = {0}
    stack = [0]
    while stack:
        for index in tree.query(geometries[stack.pop()],predicate='intersects'):
            i = int(index)
            if i not in seen:
                seen.add(i)
                stack.append(i)
    if len(seen) != len(geometries):
        raise ValueError('选中的标注必须相交或相邻；不会用凸包填充空白区域。')
    result = polygonal(unary_union(geometries))
    if result is None:
        raise ValueError('合并后未得到有效的面标注。')
    return result
