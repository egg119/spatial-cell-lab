"""Voronoi packing map and directional enrichment heatmap."""

from __future__ import annotations

from colorsys import hsv_to_rgb
from typing import Any

import numpy as np
import shapely
from matplotlib.collections import PatchCollection
from matplotlib.colors import TwoSlopeNorm, to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Patch, PathPatch
from scipy.spatial import QhullError, Voronoi
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.spatial_colocalization_results import SpatialColocalizationIndexResult
from spatial_protein_app.visualization.polygon_paths import polygon_path

POPULATION_COLORS = {
    "CD8 T": "#1F78B4",
    "CD4 T": "#FDBF6F",
    "Treg": "#E78AC3",
    "Macrophage": "#E6550D",
}
CATEGORICAL_COLORS = (
    "#1F78B4",
    "#FF7F00",
    "#33A02C",
    "#E31A1C",
    "#6A3D9A",
    "#17BECF",
    "#B15928",
    "#E78AC3",
    "#BCBD22",
    "#8C564B",
    "#A6CEE3",
    "#FDBF6F",
    "#B2DF8A",
    "#FB9A99",
    "#CAB2D6",
    "#66C2A5",
    "#FC8D62",
    "#8DA0CB",
    "#E5C494",
    "#B3B3B3",
)
OTHER_COLOR = "#D9D9D9"


def build_voronoi_cells(
    coordinates: np.ndarray,
    analysis_region: BaseGeometry,
) -> list[BaseGeometry]:
    """Return one finite Voronoi geometry per point, clipped to the analysis region."""

    points = np.asarray(coordinates, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Voronoi coordinates must have shape (n, 2).")
    if len(points) < 4 or len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Voronoi map requires at least four unique cell coordinates.")
    try:
        voronoi = Voronoi(points)
    except QhullError as error:
        raise ValueError("Voronoi map requires non-collinear cell coordinates.") from error
    regions, vertices = _finite_voronoi_regions(voronoi)
    clipped: list[BaseGeometry] = []
    for region in regions:
        polygon: BaseGeometry = Polygon(vertices[region])
        if not polygon.is_valid:
            polygon = shapely.make_valid(polygon)
        clipped.append(polygon.intersection(analysis_region))
    return clipped


def build_neighborhood_voronoi_map(
    result: SpatialColocalizationIndexResult,
    analysis_region: BaseGeometry,
    tumor: BaseGeometry | None = None,
) -> Figure:
    """Visualize local spatial packing; this map does not define enrichment."""

    figure = Figure(figsize=(8.5, 6.5))
    # Reserve stable margins for the Y label and the external legend.  Matplotlib's
    # constrained layout can clip either one after a Qt canvas resize/export.
    figure.subplots_adjust(left=0.11, right=0.77, bottom=0.10, top=0.90)
    axes = figure.add_subplot(111)
    cells = result.per_cell_neighborhoods
    selected_populations = [str(value) for value in result.parameters["selected_populations"]]
    population_colors = _population_color_map(selected_populations)
    coordinates = cells[["X_um", "Y_um"]].to_numpy(dtype=np.float64)
    fallback_reason = None
    try:
        polygons = build_voronoi_cells(coordinates, analysis_region)
    except ValueError as error:
        # Voronoi is an optional visualization, not the enrichment statistic.
        # Degenerate spatial layouts must not discard completed numerical results.
        polygons = []
        fallback_reason = str(error)
    patches: list[PathPatch] = []
    colors: list[str] = []
    for geometry, cell_type in zip(polygons, cells["CellType"].astype(str), strict=fallback_reason is None):
        color = population_colors.get(cell_type, OTHER_COLOR)
        for part in _polygon_parts(geometry):
            if part.is_empty:
                continue
            patches.append(PathPatch(polygon_path(part)))
            colors.append(color)
    collection = PatchCollection(
        patches,
        facecolors=colors,
        edgecolors="#666666",
        linewidths=0.22,
        alpha=0.9,
        rasterized=len(patches) > 10_000,
    )
    axes.add_collection(collection)
    if fallback_reason is None:
        axes.scatter(coordinates[:, 0], coordinates[:, 1], s=0.8, color="#333333", alpha=0.35, linewidths=0)
    else:
        _plot_boundary(axes, analysis_region, color="#666666", linewidth=0.7)
        axes.scatter(
            coordinates[:, 0], coordinates[:, 1], s=12,
            c=[population_colors.get(str(value), OTHER_COLOR) for value in cells["CellType"]],
            linewidths=0, alpha=0.9,
        )
        axes.text(
            0.01, 0.01, f"Cell-position fallback: {fallback_reason}\nEnrichment statistics are unchanged.",
            transform=axes.transAxes, fontsize="small", va="bottom",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
    if tumor is not None:
        _plot_boundary(axes, tumor, color="#A50F15", linewidth=0.7, alpha=0.45)
    min_x, min_y, max_x, max_y = analysis_region.bounds
    padding = max(max_x - min_x, max_y - min_y) * 0.025
    axes.set_xlim(min_x - padding, max_x + padding)
    axes.set_ylim(min_y - padding, max_y + padding)
    if str(result.parameters.get("y_axis_direction", "")).casefold() == "down":
        axes.invert_yaxis()
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("X (µm)")
    axes.set_ylabel("Y (µm)")
    axes.set_title(
        "Voronoi Neighborhood Map — visualization only" if fallback_reason is None
        else "Cell-position Map — Voronoi unavailable; visualization only"
    )
    figure.set_label("voronoi" if fallback_reason is None else "cell_position_fallback")
    labels = [*selected_populations, "Other / unselected"]
    handles = [
        Patch(
            facecolor=population_colors.get(str(label), OTHER_COLOR),
            edgecolor="#666666",
            label=str(label),
        )
        for label in labels
    ]
    axes.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize="small")
    return figure


def _population_color_map(labels: list[str]) -> dict[str, str]:
    """Assign distinct stable categorical colors to the selected populations."""

    unique_labels = list(dict.fromkeys(labels))
    colors: dict[str, str] = {}
    used: set[str] = set()
    for label in unique_labels:
        preferred = POPULATION_COLORS.get(label)
        if preferred is not None and preferred not in used:
            colors[label] = preferred
            used.add(preferred)
    available = [color for color in CATEGORICAL_COLORS if color not in used and color != OTHER_COLOR]
    extra_index = 0
    for label in unique_labels:
        if label not in colors:
            if available:
                color = available.pop(0)
            else:
                while True:
                    hue = (extra_index * 0.618033988749895) % 1.0
                    extra_index += 1
                    color = to_hex(hsv_to_rgb(hue, 0.72, 0.9))
                    if color not in used and color != OTHER_COLOR:
                        break
            colors[label] = color
            used.add(color)
    return colors


def build_enrichment_heatmap(result: SpatialColocalizationIndexResult) -> Figure:
    """Draw raw directional enrichment values with display-only robust clipping around one."""

    matrix = result.enrichment_matrix
    values = matrix.to_numpy(dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size:
        low, high = np.percentile(finite, [2, 98])
        span = max(1.0 - float(low), float(high) - 1.0, 0.1)
    else:
        span = 0.5
    vmin = max(0.0, 1.0 - span)
    vmax = 1.0 + span
    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    figure = Figure(figsize=(7, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    image = axes.imshow(values, cmap="coolwarm", norm=norm, aspect="equal")
    labels = [str(value) for value in matrix.index]
    axes.set_xticks(np.arange(len(labels)), labels=labels, rotation=35, ha="right")
    axes.set_yticks(np.arange(len(labels)), labels=labels)
    axes.set_xlabel("Neighbor / target cell type")
    axes.set_ylabel("Source cell type")
    axes.set_title("Neighborhood Enrichment Matrix")
    threshold = (vmin + vmax) / 2.0
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            text = "N/A" if not np.isfinite(value) else f"{value:.2f}"
            axes.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                color="white" if np.isfinite(value) and (value < threshold - span * 0.35 or value > threshold + span * 0.35) else "black",
                fontsize="small",
            )
    colorbar = figure.colorbar(image, ax=axes, shrink=0.82)
    colorbar.set_label("Neighborhood enrichment")
    return figure


def _finite_voronoi_regions(voronoi: Voronoi, radius: float | None = None) -> tuple[list[list[int]], np.ndarray]:
    """Reconstruct infinite 2D Voronoi regions as finite polygons."""

    if voronoi.points.shape[1] != 2:
        raise ValueError("Voronoi input must be two-dimensional.")
    new_regions: list[list[int]] = []
    new_vertices = voronoi.vertices.tolist()
    center = voronoi.points.mean(axis=0)
    extent = float(np.ptp(voronoi.points, axis=0).max())
    selected_radius = radius if radius is not None else max(extent * 4.0, 1.0)
    ridges: dict[int, list[tuple[int, int, int]]] = {}
    for (point_a, point_b), (vertex_a, vertex_b) in zip(voronoi.ridge_points, voronoi.ridge_vertices, strict=True):
        ridges.setdefault(int(point_a), []).append((int(point_b), int(vertex_a), int(vertex_b)))
        ridges.setdefault(int(point_b), []).append((int(point_a), int(vertex_a), int(vertex_b)))
    for point_index, region_index in enumerate(voronoi.point_region):
        vertices = voronoi.regions[region_index]
        if vertices and all(vertex >= 0 for vertex in vertices):
            new_regions.append([int(vertex) for vertex in vertices])
            continue
        region = [int(vertex) for vertex in vertices if vertex >= 0]
        for other_point, vertex_a, vertex_b in ridges.get(point_index, []):
            if vertex_b < 0:
                vertex_a, vertex_b = vertex_b, vertex_a
            if vertex_a >= 0:
                continue
            tangent = voronoi.points[other_point] - voronoi.points[point_index]
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            midpoint = voronoi.points[[point_index, other_point]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, normal)) * normal
            far_point = voronoi.vertices[vertex_b] + direction * selected_radius
            region.append(len(new_vertices))
            new_vertices.append(far_point.tolist())
        coordinates = np.asarray([new_vertices[vertex] for vertex in region])
        centroid = coordinates.mean(axis=0)
        angles = np.arctan2(coordinates[:, 1] - centroid[1], coordinates[:, 0] - centroid[0])
        new_regions.append(np.asarray(region)[np.argsort(angles)].astype(int).tolist())
    return new_regions, np.asarray(new_vertices)


def _polygon_parts(geometry: BaseGeometry) -> list[Any]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        return [polygon for part in geometry.geoms for polygon in _polygon_parts(part)]
    return []


def _plot_boundary(axes: Any, geometry: BaseGeometry, **kwargs: Any) -> None:
    for part in _polygon_parts(geometry):
        for ring in (part.exterior, *part.interiors):
            x, y = ring.xy
            axes.plot(np.asarray(x), np.asarray(y), **kwargs)
