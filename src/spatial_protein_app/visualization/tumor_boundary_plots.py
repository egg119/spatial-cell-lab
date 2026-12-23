"""Scientific plots for Tumor-Immune Boundary Analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.tumor_boundary_results import TumorImmuneBoundaryResult
from spatial_protein_app.visualization.polygon_paths import polygon_path

POPULATION_COLORS = ("#0072B2", "#E69F00", "#CC79A7", "#D55E00", "#56B4E9", "#009E73")
POPULATION_MARKERS = ("o", "^", "s", "D", "v", "P")


def build_tumor_boundary_spatial_map(
    result: TumorImmuneBoundaryResult,
    tumor: BaseGeometry,
    ecm: BaseGeometry | None,
    tissue: BaseGeometry | None,
) -> Figure:
    """Draw tissue, tumor, COL1 ECM, outward bands, and selected immune cells."""

    figure = Figure(figsize=(8.5, 6.5), constrained_layout=True)
    axes = figure.add_subplot(111)
    extent = tissue if tissue is not None else tumor.buffer(float(result.parameters["distance_band_edges_um"][-1]))
    display_tissue = extent.simplify(1.0, preserve_topology=True)
    display_tumor = tumor.simplify(1.0, preserve_topology=True)
    _fill_geometry(axes, display_tissue, facecolor="#F7F7F7", edgecolor="#BDBDBD", alpha=0.55, label="Analysis domain")
    _fill_geometry(axes, display_tumor, facecolor="#F4A3A3", edgecolor="#9E1B32", alpha=0.42, label="Tumor")
    if ecm is not None:
        display_ecm = ecm.simplify(1.0, preserve_topology=True)
        _fill_geometry(axes, display_ecm, facecolor="#66C2A4", edgecolor="#238B45", alpha=0.28, label="Annotated ECM")

    edges = [float(value) for value in result.parameters["distance_band_edges_um"]]
    line_colors = ("#636363", "#756BB1", "#3182BD", "#31A354", "#E6550D", "#A63603")
    for index, edge in enumerate(edges[1:]):
        color = line_colors[index % len(line_colors)]
        clipped = display_tumor.buffer(edge).intersection(display_tissue)
        _plot_geometry_boundary(
            axes,
            clipped,
            color=color,
            linewidth=0.9,
            linestyle="--",
            alpha=0.9,
            label=f"{edge:g} µm",
        )

    cells = result.cell_distances
    for index, population in enumerate(result.parameters["selected_populations"]):
        color = POPULATION_COLORS[index % len(POPULATION_COLORS)]
        marker = POPULATION_MARKERS[(index + index // len(POPULATION_COLORS)) % len(POPULATION_MARKERS)]
        subset = cells.loc[cells["CellType"].eq(str(population))]
        axes.scatter(
            subset["X_um"],
            subset["Y_um"],
            s=7,
            marker=marker,
            alpha=0.72,
            linewidths=0,
            color=color,
            label=str(population),
            rasterized=len(subset) > 50_000,
        )
    axes.set_title("Tumor-Immune Boundary Analysis")
    axes.set_xlabel("X (µm)")
    axes.set_ylabel("Y (µm)")
    axes.set_aspect("equal", adjustable="box")
    min_x, min_y, max_x, max_y = extent.bounds
    padding = max(max_x - min_x, max_y - min_y) * 0.025
    axes.set_xlim(min_x - padding, max_x + padding)
    axes.set_ylim(min_y - padding, max_y + padding)
    if str(result.parameters.get("y_axis_direction", "")).casefold() == "down":
        axes.invert_yaxis()
    axes.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize="small", frameon=False)
    return figure


def build_tumor_boundary_quantification(result: TumorImmuneBoundaryResult) -> Figure:
    """Combine ECM percentage and immune density against shared distance midpoints."""

    figure = Figure(figsize=(8, 7), constrained_layout=True)
    x = result.statistics["Band midpoint (µm)"]
    if "ECM (%)" in result.statistics:
        ecm_axes, immune_axes = figure.subplots(2, 1, sharex=True)
        ecm_axes.plot(x, result.statistics["ECM (%)"], marker="o", linewidth=1.8, color="#238B45")
        ecm_axes.set_title("ECM fraction by distance from tumor boundary")
        ecm_axes.set_ylabel("ECM area (%)")
        ecm_axes.set_ylim(0, 100)
        ecm_axes.grid(alpha=0.22)
    else:
        immune_axes = figure.add_subplot(111)

    for index, population in enumerate(result.parameters["selected_populations"]):
        color = POPULATION_COLORS[index % len(POPULATION_COLORS)]
        marker = POPULATION_MARKERS[(index + index // len(POPULATION_COLORS)) % len(POPULATION_MARKERS)]
        immune_axes.plot(
            x,
            result.statistics[f"{population} density (cells/mm²)"],
            marker=marker,
            linewidth=1.5,
            color=color,
            label=str(population),
        )
    immune_axes.set_title("Immune cell density by distance from tumor boundary")
    immune_axes.set_xlabel("Distance from tumor boundary (µm)")
    immune_axes.set_ylabel("Cells/mm²")
    immune_axes.grid(alpha=0.22)
    immune_axes.legend(loc="best", frameon=False)
    return figure


def build_ecm_distance_histogram(
    result: TumorImmuneBoundaryResult,
    population: str,
    *,
    log_x: bool = False,
) -> Figure:
    """Plot immune-to-ECM distances with an optional full-tail log X axis."""

    figure = Figure(figsize=(8, 5), constrained_layout=True)
    axes = figure.add_subplot(111)
    values = result.ecm_distances.loc[
        result.ecm_distances["CellType"].eq(population), "DistanceToECM_um"
    ].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size and log_x:
        display = values[values > 0]
        if display.size:
            bin_count = max(10, min(50, int(np.sqrt(max(1, display.size)))))
            log_bins = np.geomspace(display.min() / 1.01, display.max() * 1.01, bin_count + 1).tolist()
            axes.hist(display, bins=log_bins, color="#3182BD", edgecolor="white", linewidth=0.45, alpha=0.9)
        else:
            axes.text(0.5, 0.5, "No positive distances", transform=axes.transAxes, ha="center", va="center")
        axes.set_xscale("log")
        omitted = int((values <= 0).sum())
        if omitted:
            axes.text(
                0.99,
                0.96,
                f"Zero/non-positive: {omitted} (not shown on log axis)",
                transform=axes.transAxes,
                ha="right",
                va="top",
                fontsize="small",
                color="#555555",
            )
    elif values.size:
        upper = float(np.percentile(values, 99))
        if upper <= 0:
            upper = float(values.max())
        display = values[values <= upper] if upper > 0 else values
        bins = max(10, min(50, int(np.sqrt(max(1, display.size)))))
        axes.hist(display, bins=bins, color="#3182BD", edgecolor="white", linewidth=0.45, alpha=0.9)
        if upper > 0 and np.any(values > upper):
            axes.set_xlim(0, upper)
            axes.text(
                0.99,
                0.96,
                "Display limited to the 99th percentile",
                transform=axes.transAxes,
                ha="right",
                va="top",
                fontsize="small",
                color="#555555",
            )
    else:
        axes.text(0.5, 0.5, "No cells for the selected subtype", transform=axes.transAxes, ha="center", va="center")
    axes.set_title(f"{population} → ECM distance distribution")
    axes.set_xlabel("Distance to ECM (µm)")
    axes.set_ylabel("Cell count")
    axes.grid(axis="y", alpha=0.2)
    return figure


def _geometry_parts(geometry: BaseGeometry) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    return [polygon for part in getattr(geometry, "geoms", ()) for polygon in _geometry_parts(part)]


def _fill_geometry(axes: Axes, geometry: BaseGeometry, **kwargs: Any) -> None:
    first = True
    label = kwargs.pop("label", None)
    for part in _geometry_parts(geometry):
        axes.add_patch(PathPatch(polygon_path(part), label=label if first else None, **kwargs))
        first = False


def _plot_geometry_boundary(axes: Axes, geometry: BaseGeometry, **kwargs: Any) -> None:
    first = True
    label = kwargs.pop("label", None)
    for part in _geometry_parts(geometry):
        for ring in (part.exterior, *part.interiors):
            x, y = ring.xy
            axes.plot(np.asarray(x), np.asarray(y), label=label if first else None, **kwargs)
            first = False
