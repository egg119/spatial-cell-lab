"""Matplotlib renderers for spatial point-pattern results."""

from __future__ import annotations

import warnings
from textwrap import fill

import numpy as np
import pandas as pd
from matplotlib.collections import EllipseCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, PathPatch
from shapely.geometry import MultiPolygon, Polygon

from spatial_protein_app.models.point_pattern_results import PointPatternResult
from spatial_protein_app.visualization.polygon_paths import polygon_path


def build_ripley_k_plot(result: PointPatternResult) -> Figure:
    """Render the captured 2D self-K estimator and its planar Poisson reference."""

    if result.parameters.get("dimensions") != "2d":
        raise ValueError("The Ripley K primary plot is only defined for 2D self-K results.")
    radius, observed = _curve_values(result.statistics, "K_r")
    reference_radius, reference = _curve_values(result.statistics, "CSR_K_reference")
    unit_value = str(result.parameters["coordinate_unit"])
    unit = "coordinate units" if unit_value.casefold() == "unknown" else unit_value
    figure = Figure(figsize=(7, 6.5), constrained_layout=True)
    grid = figure.add_gridspec(2, 1, height_ratios=(1, .10))
    axes = figure.add_subplot(grid[0])
    axes.plot(radius, observed, color="#4C72B0", linewidth=2, label="Observed K(r)")
    axes.plot(reference_radius, reference, color="black", linestyle=":", linewidth=1.6,
              label="Poisson reference πr²")
    axes.set(xlabel=f"r ({unit})", ylabel=f"K(r) ({unit}²)", xlim=(0, float(radius.max())), ylim=(0, None))
    # Let the existing responsive canvas use all available width. A forced
    # square makes the main plot/legend unreadably tiny in a 1000x700 window.
    axes.tick_params(labelsize=10)
    axes.legend(loc="upper left", frameon=False, fontsize=10)
    context = (f"Sample: {result.parameters['sample']} | {result.parameters['population']} | "
               f"N = {result.parameters['valid_cells']:,}")
    axes.set_title(fill(context, 85), fontsize=9, pad=8)
    figure.suptitle("Ripley's K(r) — 2D self-K", fontsize=13)
    note = figure.add_subplot(grid[1])
    note.set_axis_off()
    note.text(.5, .5, f"Window: selected-cell XY bounding box; A = {result.parameters['bounding_measure']:.6g} {unit}²\n"
              "Uncorrected; no confidence envelope or significance test.",
              ha="center", va="center", fontsize=8, transform=note.transAxes)
    return figure


def build_point_pattern_figures(result: PointPatternResult) -> dict[str, Figure]:
    """One frozen Result drives the GUI, Viewer, selective export and Batch."""

    unit = str(result.parameters["coordinate_unit"])
    figures: dict[str, Figure] = {}
    if not result.population_cells.empty:
        figures["spatial_map"] = build_point_pattern_spatial_map(
            result.population_cells, population_label=str(result.parameters["population"]), coordinate_unit=unit,
        )
        figures["spatial_map"].axes[0].set_title(
            f"Spatial distribution: {result.parameters['population']}\nSample: {result.parameters['sample']}"
        )
    if not result.statistics.empty:
        figures["ripley_l"] = build_combined_ripley_plot(result.statistics, coordinate_unit=unit)
        if result.parameters["dimensions"] == "2d":
            figures["ripley_k"] = build_ripley_k_plot(result)
        else:
            figures["ripley_l"].suptitle("3D CytoMAP-compatible — not canonical 3D Ripley L", fontsize=10)
    if not result.window_statistics.empty:
        figures["spatial_radius_map"] = build_window_spatial_map(result)
        figures["ripley_k_window"] = build_window_ripley_k_plot(result)
    return figures


def build_window_ripley_k_plot(result: PointPatternResult) -> Figure:
    """Render the new common-window estimator, never the legacy bbox K/L values."""

    if result.parameters.get("dimensions") != "2d" or result.window_statistics.empty:
        raise ValueError("The common-window Ripley K plot requires a 2D Self-K or Cross-K result.")
    radius, observed = _curve_values(result.window_statistics, "K_r_window")
    reference_radius, reference = _curve_values(result.window_statistics, "CSR_K_reference_window")
    # Display starts at the first measured positive radius (10 when step=10).
    # Keep r=0 and every original value in Result/CSV; never rebase K to zero.
    positive, reference_positive = radius > 0, reference_radius > 0
    if not positive.any() or not reference_positive.any():
        raise ValueError("The common-window curve requires a positive sampled radius.")
    marker = "o" if np.count_nonzero(positive) == 1 else None
    parameters = result.parameters
    unit = _window_coordinate_unit(result)
    mode = "Self-K (A = B)" if parameters["pattern_mode"] == "self" else "Cross-K (A → B)"
    figure = Figure(figsize=(7, 6.5), constrained_layout=True)
    grid = figure.add_gridspec(2, 1, height_ratios=(1, .13))
    axes = figure.add_subplot(grid[0])
    axes.plot(radius[positive], observed[positive], color="#4C72B0", linewidth=2, marker=marker, label="Observed K(r)")
    axes.plot(reference_radius[reference_positive], reference[reference_positive], color="black", linestyle=":", linewidth=1.6,
              marker="o" if np.count_nonzero(reference_positive) == 1 else None, label="Poisson reference πr²")
    axes.set(xlabel=f"r ({unit})", ylabel=f"K(r) ({unit}²)", xlim=(0, float(radius.max())), ylim=(0, None))
    axes.tick_params(labelsize=10)
    axes.legend(loc="upper left", frameon=False, fontsize=10)
    context = (f"Sample: {parameters['sample']} | A: {parameters['population_A']} | "
               f"B: {parameters['population_B']} | nA = {parameters['n_A']:,}, nB = {parameters['n_B']:,}")
    axes.set_title(fill(context, 85), fontsize=9, pad=8)
    figure.suptitle(f"Ripley's K(r) — 2D {mode}", fontsize=13)
    note = figure.add_subplot(grid[1])
    note.set_axis_off()
    window = str(parameters["window_source"]).replace("_", " ")
    note.text(.5, .5, f"Common window: {window}; area = {parameters['window_area']:.6g} {unit}²\n"
              f"Curve starts at r = {radius[positive][0]:g} {unit}; full table retains r = 0.\n"
              "Uncorrected; no confidence envelope or significance test.",
              ha="center", va="center", fontsize=8, transform=note.transAxes)
    return figure


def build_window_spatial_map(result: PointPatternResult) -> Figure:
    """Show real A/B cells, the observation window and physical search-radius circles."""

    if result.parameters.get("dimensions") != "2d" or result.window_statistics.empty:
        raise ValueError("The spatial radius map requires a 2D common-window result.")
    geometry = result.window_geometry
    if not isinstance(geometry, Polygon | MultiPolygon) or geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
        raise ValueError("The spatial radius map requires a valid Polygon/MultiPolygon observation window.")
    cells = result.window_cells
    if cells.empty or not {"x", "y", "is_A", "is_B"} <= set(cells.columns):
        raise ValueError("The spatial radius map requires captured XY cells and A/B memberships.")
    coordinates = cells[["x", "y"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(coordinates.to_numpy(dtype=np.float64)).all():
        raise ValueError("The spatial radius map requires finite captured coordinates.")
    parameters = result.parameters
    displayed = _window_display_cells(cells, int(parameters.get("display_max_points", 100_000)),
                                      int(parameters.get("display_seed", 42)))
    unit = _window_coordinate_unit(result)
    marker_size = float(parameters["marker_size"])
    radius = float(parameters["window_maximum_distance"])
    if not np.isfinite([marker_size, radius]).all() or min(marker_size, radius) <= 0:
        raise ValueError("Captured marker size and search radius must be finite and positive.")
    figure = Figure(figsize=(8.5, 6.5), constrained_layout=True)
    grid = figure.add_gridspec(2, 1, height_ratios=(1, .15))
    axes = figure.add_subplot(grid[0])
    groups = [
        (~displayed["is_A"].astype(bool) & ~displayed["is_B"].astype(bool), "Other cells in W", "#BDBDBD", .35),
        (displayed["is_A"].astype(bool), fill(f"A: {parameters['population_A']}", 32), "#1F77B4", .8),
    ]
    if parameters["pattern_mode"] == "cross":
        groups.append((displayed["is_B"].astype(bool), fill(f"B: {parameters['population_B']}", 32), "#FF7F0E", .8))
    for mask, label, color, alpha in groups:
        selected = displayed.loc[mask]
        if not selected.empty:
            axes.scatter(selected["x"], selected["y"], s=marker_size, color=color, alpha=alpha,
                         linewidths=0, label=label, zorder=2, rasterized=len(selected) > 50_000)
    # One true data-unit circle per eligible A row, independent of scatter
    # sampling. A shared path avoids allocating N Python Circle objects.
    centers = cells.loc[cells["is_A"].astype(bool), ["x", "y"]].to_numpy(dtype=np.float64)
    circle_face = (.62, .66, .69, .28)
    circle_edge = (.24, .27, .29, .9)
    if len(centers):
        circles = EllipseCollection(
            widths=[2 * radius], heights=[2 * radius], angles=[0], units="xy",
            offsets=centers, offset_transform=axes.transData, facecolors=[circle_face],
            edgecolors=[circle_edge], linewidths=1.15, zorder=1, label="_nolegend_",
            rasterized=len(centers) > 50_000,
        )
        circles.set_gid("search_radius_circles")
        axes.add_collection(circles, autolim=False)
    polygons = [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)
    for index, polygon in enumerate(polygons):
        axes.add_patch(PathPatch(polygon_path(polygon), facecolor="none", edgecolor="#424242", linewidth=1,
                                 zorder=3, label="Observation window W" if index == 0 else None))
    minimum_x, minimum_y, maximum_x, maximum_y = geometry.bounds
    padding_x, padding_y = .035 * (maximum_x - minimum_x), .035 * (maximum_y - minimum_y)
    axes.set(xlabel=f"X ({unit})", ylabel=f"Y ({unit})", xlim=(minimum_x - padding_x, maximum_x + padding_x),
             ylim=(minimum_y - padding_y, maximum_y + padding_y))
    axes.set_aspect("equal", adjustable="box")
    mode = "Self-K: A = B" if parameters["pattern_mode"] == "self" else "Cross-K: A → B"
    axes.set_title(f"Cell distribution and search radius — {mode}\nSample: {parameters['sample']}", fontsize=11)
    handles, labels = axes.get_legend_handles_labels()
    if len(centers):
        handles.append(Circle((0, 0), 1, facecolor=circle_face, edgecolor=circle_edge, linewidth=1.15))
        labels.append(fill(f"Every A: radius = {radius:g} {unit}", 32))
    axes.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, frameon=False, fontsize=8)
    note = figure.add_subplot(grid[1])
    note.set_axis_off()
    sampling = (f"Deterministic, type-stratified scatter sample: {len(displayed):,}/{len(cells):,} cells; "
                if len(displayed) < len(cells) else f"Showing all {len(cells):,} cell points in W; ")
    window = str(parameters["window_source"]).replace("_", " ")
    note.text(.5, .5, fill(f"Window: {window}. {sampling}{len(centers):,} radius circles cover every A cell (no circle sampling); "
                         "statistics use all eligible cells. "
                         "Circles illustrate the maximum search radius, not cell size or confidence intervals.", 105),
              ha="center", va="center", fontsize=8, transform=note.transAxes)
    return figure


def _window_coordinate_unit(result: PointPatternResult) -> str:
    value = str(result.parameters["coordinate_unit"])
    return "coordinate units" if value.casefold() == "unknown" else value


def _window_display_cells(cells: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    """Keep rare A/B groups visible while bounding deterministic display-only sampling."""

    if limit < 3:
        raise ValueError("The display-point budget must be at least three.")
    if len(cells) <= limit:
        return cells
    a, b = cells["is_A"].astype(bool), cells["is_B"].astype(bool)
    groups = [cells.loc[mask] for mask in (a, ~a & b, ~a & ~b) if mask.any()]
    counts = [min(len(group), limit // len(groups)) for group in groups]
    remainder = limit - sum(counts)
    for index in sorted(range(len(groups)), key=lambda value: len(groups[value]), reverse=True):
        increment = min(remainder, len(groups[index]) - counts[index])
        counts[index] += increment
        remainder -= increment
    return pd.concat([group.sample(count, random_state=seed + index)
                      for index, (group, count) in enumerate(zip(groups, counts, strict=True))]).sort_index()


def build_point_pattern_spatial_map(
    population_cells: pd.DataFrame,
    *,
    population_label: str,
    coordinate_unit: str,
    marker_size: float = 4.0,
    alpha: float = 0.55,
    max_display_points: int = 250_000,
) -> Figure:
    """Plot selected population XY positions with deterministic display sampling."""

    if not {"x", "y"} <= set(population_cells.columns):
        raise ValueError("Population cells require x and y columns for the spatial map.")
    cells = population_cells[["x", "y"]].apply(pd.to_numeric, errors="coerce")
    cells = cells.loc[np.isfinite(cells.to_numpy(dtype=np.float64)).all(axis=1)]
    if cells.empty:
        raise ValueError("No finite XY coordinates are available for the spatial map.")
    if len(cells) > max_display_points:
        cells = cells.sample(max_display_points, random_state=42)
    figure = Figure(figsize=(8, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    axes.scatter(
        cells["x"],
        cells["y"],
        s=marker_size,
        alpha=alpha,
        linewidths=0,
        rasterized=len(cells) > 50_000,
    )
    unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set_title(f"Spatial distribution: {population_label}")
    axes.set_xlabel(f"X ({unit})")
    axes.set_ylabel(f"Y ({unit})")
    axes.set_aspect("equal", adjustable="box")
    return figure


def build_ripley_l_plot(statistics: pd.DataFrame, *, coordinate_unit: str) -> Figure:
    """Deprecated separate plot; use build_combined_ripley_plot instead."""

    warnings.warn(
        "build_ripley_l_plot is deprecated; use build_combined_ripley_plot instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    radius, values = _curve_values(statistics, "L_r")
    figure = Figure(figsize=(8, 5), constrained_layout=True)
    axes = figure.add_subplot(111)
    axes.plot(radius, values, marker="o", markersize=3.5, linewidth=1.4, label="Observed")
    unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set_title("Ripley L Function")
    axes.set_xlabel(f"Interaction radius ({unit})")
    axes.set_ylabel(f"Ripley L(r) ({unit})")
    axes.legend(loc="best")
    axes.grid(alpha=0.2)
    return figure


def build_l_minus_r_plot(statistics: pd.DataFrame, *, coordinate_unit: str) -> Figure:
    """Deprecated separate plot; use build_combined_ripley_plot instead."""

    warnings.warn(
        "build_l_minus_r_plot is deprecated; use build_combined_ripley_plot instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    radius, values = _curve_values(statistics, "L_minus_r")
    figure = Figure(figsize=(8, 5), constrained_layout=True)
    axes = figure.add_subplot(111)
    axes.plot(radius, values, marker="o", markersize=3.5, linewidth=1.4, label="Observed L(r) - r")
    axes.axhline(0.0, color="#555555", linewidth=1.0, linestyle="--", label="CSR reference")
    unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set_title("Ripley L(r) - r")
    axes.set_xlabel(f"Interaction radius ({unit})")
    axes.set_ylabel(f"L(r) - r ({unit})")
    axes.legend(loc="best")
    axes.grid(alpha=0.2)
    return figure


def build_combined_ripley_plot(statistics: pd.DataFrame, *, coordinate_unit: str) -> Figure:
    """Show unchanged L(r) and L(r)-r values on one shared radius axis."""
    figure = Figure(figsize=(8, 5), constrained_layout=True)
    axes = figure.add_subplot(111)
    for column, label, color in (("L_r", "L(r)", "#0066CC"), ("L_minus_r", "L(r) - r", "#D95F02")):
        radius, values = _curve_values(statistics, column)
        axes.plot(radius, values, color=color, linewidth=1.5, label=label)
    axes.axhline(0, color="0.6", linestyle="--", linewidth=0.8)
    unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set(xlabel=f"Interaction radius r ({unit})", ylabel=f"L(r), L(r)-r ({unit})",
             title="Ripley L(r) and L(r)-r")
    axes.legend(loc="best")
    axes.grid(alpha=0.2)
    return figure


def _curve_values(statistics: pd.DataFrame, value_column: str) -> tuple[np.ndarray, np.ndarray]:
    required = {"radius", value_column}
    if not required <= set(statistics.columns):
        raise ValueError(f"Statistics table requires columns: {', '.join(sorted(required))}.")
    numeric = statistics[["radius", value_column]].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
    if not finite.any():
        raise ValueError(f"No finite {value_column} values are available to plot.")
    return (
        numeric.loc[finite, "radius"].to_numpy(dtype=np.float64),
        numeric.loc[finite, value_column].to_numpy(dtype=np.float64),
    )
