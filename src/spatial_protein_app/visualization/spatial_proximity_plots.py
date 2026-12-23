"""Static Phase 2A distance and local-count scientific figures."""

from __future__ import annotations

from inspect import signature
from textwrap import fill
from typing import Any, cast

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from scipy.stats import gaussian_kde
from shapely.geometry import MultiPolygon, Polygon

from spatial_protein_app.models.spatial_results import NearestNeighborResult
from spatial_protein_app.visualization.cytomap_style import (
    get_cytomap_continuous_cmap,
    get_cytomap_norm,
)
from spatial_protein_app.visualization.polygon_paths import polygon_path


def build_distance_distribution(table: pd.DataFrame, *, log_x: bool = False) -> Figure:
    """Build a linear or log-X nearest-distance histogram and boxplot."""

    values = pd.to_numeric(table["nearest_distance"], errors="coerce").to_numpy(dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("No finite nearest-neighbor distances are available to plot.")
    figure = Figure(figsize=(8, 5), constrained_layout=True)
    histogram = figure.add_subplot(2, 1, 1)
    boxplot = figure.add_subplot(2, 1, 2)
    bin_count = min(100, max(10, int(np.sqrt(len(values)))))
    displayed = values[values > 0] if log_x else values
    if displayed.size:
        bins: int | list[float] = (
            np.geomspace(displayed.min() / 1.01, displayed.max() * 1.01, bin_count + 1).tolist()
            if log_x
            else bin_count
        )
        histogram.hist(displayed, bins=bins, color="#2878B5", edgecolor="white", linewidth=0.35)
        orientation = (
            {"orientation": "horizontal"}
            if "orientation" in signature(boxplot.boxplot).parameters
            else {"vert": False}
        )
        boxplot.boxplot(displayed, showfliers=True, **orientation)
    else:
        for axes in (histogram, boxplot):
            axes.text(0.5, 0.5, "No positive distances", transform=axes.transAxes, ha="center", va="center")
    if log_x:
        histogram.set_xscale("log")
        boxplot.set_xscale("log")
        omitted = int((values <= 0).sum())
        if omitted:
            histogram.text(
                0.98,
                0.95,
                f"Zero/non-positive: {omitted} (not shown on log axis)",
                transform=histogram.transAxes,
                ha="right",
                va="top",
                fontsize="small",
                color="#555555",
            )
    histogram.set_title("Nearest-neighbor distance distribution")
    histogram.set_xlabel("Distance (coordinate units)")
    histogram.set_ylabel("Source-cell count")
    boxplot.set_xlabel("Distance (coordinate units)")
    boxplot.set_yticks([])
    return figure


def estimate_nearest_density(
    values: np.ndarray, *, grid_points: int = 512, log_x: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Display-only reflected Scott KDE of full raw distances, or honest atoms.

    g(x)=f(x)+f(-x), x>=0, integrates to one on the half-line. Normalize
    the displayed finite interval by its exact kernel integral, not by counts.
    Scaling before fitting protects covariance calculations at small/large units.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values) & (values >= 0)]
    metadata: dict[str, Any] = {"N": len(values), "zeros": int(np.count_nonzero(values == 0)), "kind": "empty"}
    if not len(values):
        return np.array([]), np.array([]), metadata
    unique, counts = np.unique(values, return_counts=True)
    if len(values) < 3 or len(unique) == 1:
        metadata.update(kind="mass", reason="Too few or constant distances; KDE not estimated")
        return unique, counts / len(values), metadata
    scale = float(values.max())
    try:
        kernel = gaussian_kde(values / scale, bw_method="scott")
        h_scaled = float(np.sqrt(kernel.covariance[0, 0]))
        if not np.isfinite(h_scaled) or h_scaled <= np.finfo(float).eps:
            raise ValueError("Unstable bandwidth")
        upper = 1. + 4. * h_scaled
        lower = min(float(values[values > 0].min() / scale), h_scaled) / 100 if log_x else 0.
        x_scaled = np.geomspace(lower, upper, grid_points) if log_x else np.linspace(0., upper, grid_points)
        normalization = kernel.integrate_box_1d(-upper, upper)
        density = (kernel(x_scaled) + kernel(-x_scaled)) / (scale * normalization)
        x = x_scaled * scale
        if not np.isfinite(x).all() or not np.isfinite(density).all():
            raise ValueError("Density display exceeds numeric range")
        metadata.update(kind="kde", bandwidth=h_scaled * scale, reflected_interval_mass=float(normalization))
        return x, density, metadata
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        # A normalized histogram is explicitly labelled; no invented smooth peak.
        edges = np.histogram_bin_edges(values, bins=min(64, max(2, int(np.sqrt(len(values))))))
        heights, edges = np.histogram(values, bins=edges, density=True)
        metadata.update(kind="histogram", reason="Unstable KDE; normalized histogram", edges=edges)
        return (edges[:-1] + edges[1:]) / 2, heights, metadata


def build_nearest_density_plot(result: NearestNeighborResult) -> Figure:
    """Adjacent KDE curve and count histogram of the same full raw distances."""
    samples = result.table.sample_id.astype(str).unique().tolist()
    figure = Figure(figsize=(9, max(7, 7 * len(samples))), constrained_layout=True)
    unit = str(result.parameters["coordinate_unit"])
    unit = "coordinate units" if unit.casefold() == "unknown" else unit
    log_x = result.parameters.get("distance_display_xscale") == "log"
    for index, sample in enumerate(samples):
        axes = figure.add_subplot(2 * len(samples), 1, 2 * index + 1)
        raw = pd.to_numeric(result.table.loc[result.table.sample_id.astype(str).eq(sample), "nearest_distance"], errors="coerce")
        x, y, details = estimate_nearest_density(raw.to_numpy(dtype=float),
            grid_points=int(result.parameters.get("density_grid_points", 512)), log_x=log_x)
        positive = x > 0 if log_x else np.ones(len(x), dtype=bool)
        if details["kind"] == "kde":
            axes.plot(x, y, color="#4C83B5", linewidth=2)
            axes.fill_between(x, y, color="#4C83B5", alpha=.24)
            note = f"Reflected Gaussian KDE; Scott h={details['bandwidth']:.4g} {unit}; full N={details['N']:,}"
        elif details["kind"] == "mass":
            axes.vlines(x[positive], 0, y[positive], color="#4C83B5", linewidth=2)
            axes.scatter(x[positive], y[positive], color="#4C83B5", s=25)
            note = str(details["reason"])
        elif details["kind"] == "histogram":
            edges = details["edges"]
            axes.bar(x[positive], y[positive], width=np.diff(edges)[positive], color="#4C83B5", alpha=.3, edgecolor="white")
            note = str(details["reason"])
        else:
            axes.text(.5, .5, "No finite nearest-target distances; N = 0", ha="center", transform=axes.transAxes)
            note = "No KDE or fabricated values."
        finite = raw.to_numpy(dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite):
            note = f"N={len(finite):,}; mean={np.mean(finite):.4g}, median={np.median(finite):.4g} {unit}. " + note
        if log_x:
            axes.set_xscale("log")
            if len(x) and not positive.any():
                axes.text(.5, .5, "All distances are zero; no positive values on log X", ha="center", transform=axes.transAxes)
            note += f"; zeros={details['zeros']} (x=0 not shown; raw data retained). Original-distance density, not log-density."
        else:
            axes.set_xlim(left=0)
        axes.set_ylim(bottom=0)
        axes.set_xlabel(f"Min distance ({unit})")
        axes.set_ylabel("Probability mass" if details["kind"] == "mass" else f"Probability density (1/{unit})")
        direction = f"{result.parameters['source_population']} → nearest {result.parameters['target_population']}"
        axes.set_title(fill(f"{direction} | Sample: {sample}", 90), fontsize=11)
        axes.text(.98, .97, fill(note, 90), transform=axes.transAxes, ha="right", va="top", fontsize=8)
        histogram = figure.add_subplot(2 * len(samples), 1, 2 * index + 2)
        displayed = finite[finite > 0] if log_x else finite
        if displayed.size:
            bins = min(100, max(10, int(np.sqrt(len(displayed)))))
            histogram_bins: int | list[float] = (
                np.geomspace(displayed.min() / 1.01, displayed.max() * 1.01, bins + 1).tolist() if log_x else bins)
            histogram.hist(displayed, bins=histogram_bins, color="#2878B5", edgecolor="white", linewidth=.5)
        else:
            histogram.text(.5, .5, "No positive distances on log X" if log_x else "No finite distances", ha="center",
                           transform=histogram.transAxes)
        histogram.set_xscale("log" if log_x else "linear")
        if not log_x:
            histogram.set_xlim(left=0)
        histogram.set_ylim(bottom=0)
        histogram.set_xlabel(f"Min distance ({unit})")
        histogram.set_ylabel("Source-cell count")
        histogram.set_title("Nearest-distance histogram (full data)")
        histogram.text(.98, .97, f"Displayed N={len(displayed):,}; full finite N={len(finite):,}" +
                       (f"; zeros omitted on log X={details['zeros']}" if log_x else ""),
                       transform=histogram.transAxes, ha="right", va="top", fontsize=8)
    return figure


def build_nearest_connections_plot(result: NearestNeighborResult) -> Figure:
    """Draw index-captured endpoint pairs, never a reconstructed nearest search."""
    if result.context_cells.empty or result.pair_coordinates.empty:
        raise ValueError("No frozen row-identity endpoint snapshot is available; do not guess a nearest connection by CellID.")
    samples = result.table.sample_id.astype(str).unique().tolist()
    figure = Figure(figsize=(9, max(5.5, 4.5 * len(samples))), constrained_layout=True)
    types = sorted(result.context_cells.cell_type.astype(str).unique())
    palette = {name: (colormaps["tab10" if len(types) <= 10 else "tab20"](index)
                      if len(types) <= 20 else colormaps["hsv"](index / len(types)))
               for index, name in enumerate(types)}
    unit = str(result.parameters["coordinate_unit"])
    unit = "coordinate units" if unit.casefold() == "unknown" else unit
    p = result.parameters
    for index, sample in enumerate(samples):
        axes = figure.add_subplot(len(samples), 1, index + 1)
        context = result.context_cells.loc[result.context_cells.sample_id.astype(str).eq(sample)]
        pairs = result.pair_coordinates.loc[result.pair_coordinates.sample_id.astype(str).eq(sample)]
        valid = np.isfinite(pairs[["source_x", "source_y", "target_x", "target_y"]].to_numpy(dtype=float)).all(axis=1)
        pairs = pairs.loc[valid & pairs.target_row_key.ge(0)]
        total_edges = len(pairs)
        maximum = int(p.get("display_max_edges_per_sample", 10000))
        if len(pairs) > maximum:
            pairs = pairs.sample(maximum, random_state=int(p.get("display_seed", 42)))
        segments = pairs[["source_x", "source_y", "target_x", "target_y"]].to_numpy(dtype=float).reshape(-1, 2, 2)
        lines = LineCollection(segments, colors="#D86473", linewidths=.8, alpha=.75, zorder=2,
                               label=f"A → nearest B ({len(pairs):,}/{total_edges:,} pairs)")
        lines.set_gid("nearest_pairs")
        axes.add_collection(lines)
        point_limit = int(p.get("display_max_points_per_sample", 100000))
        displayed = context.sample(point_limit, random_state=int(p.get("display_seed", 42))) if len(context) > point_limit else context
        endpoint_keys = np.unique(pairs[["source_row_key", "target_row_key"]].to_numpy())
        displayed = pd.concat([displayed, context.loc[context.row_key.isin(endpoint_keys)]]).drop_duplicates("row_key")
        for cell_type, group in displayed.groupby("cell_type", sort=True):
            role = (" [A]" if group.is_source.any() else "") + (" [B]" if group.is_target.any() else "")
            axes.scatter(group.x, group.y, s=float(p.get("marker_size", 5)), color=palette[str(cell_type)],
                         alpha=.95 if role else .25, linewidths=0, label=fill(str(cell_type) + role, 28),
                         zorder=3 if role else 1,
                         rasterized=len(group) > 50000)
        geometry = result.tissue_outline
        if isinstance(geometry, Polygon | MultiPolygon):
            polygons = [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)
            for polygon in polygons:
                axes.add_patch(PathPatch(polygon_path(polygon), facecolor="none", edgecolor="#555555", lw=.7, zorder=4))
        axes.autoscale_view()
        axes.set_aspect("equal", adjustable="box")
        projection = "\nXY projection of 3D nearest-neighbor pairs" if p["dimension_mode"] == "3d" else ""
        direction = f"{p['source_population']} → nearest {p['target_population']} | Sample: {sample}"
        axes.set_title(fill(direction, 90) + projection, fontsize=10)
        axes.set_xlabel(f"X ({unit})")
        axes.set_ylabel(f"Y ({unit})")
        legend = axes.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=7)
        for handle in legend.legend_handles:
            if handle is not None:
                handle.set_alpha(1.)
        axes.text(.5, -.15, f"Points: {len(displayed):,}/{len(context):,}; pairs: {len(pairs):,}/{total_edges:,}. "
                  "Deterministic display only; statistics use all valid sources.",
                  ha="center", transform=axes.transAxes, fontsize=8)
    return figure


def build_nearest_neighbor_figures(result: NearestNeighborResult) -> dict[str, Figure]:
    """One captured Result feeds the 6.1 GUI, Viewer, Export and Batch."""
    figures = {"nearest_connections": build_nearest_connections_plot(result), "nearest_density": build_nearest_density_plot(result)}
    values = pd.to_numeric(result.table.nearest_distance, errors="coerce").to_numpy(dtype=float)
    if np.isfinite(values).any():
        figures["distribution"] = build_distance_distribution(result.table, log_x=result.parameters.get("distance_display_xscale") == "log")
        figures["spatial_map"] = build_spatial_value_map(
            result.table, value_column="nearest_distance", title="Legacy nearest-distance colour map",
            colorbar_label=f"Nearest distance ({result.parameters['coordinate_unit']})",
            coordinate_unit=str(result.parameters["coordinate_unit"]), zero_based=True,
            display_clipping=bool(result.parameters.get("display_clipping_1_99", True)),
        )
        artist = figures["spatial_map"].axes[0].collections[0]
        # Derived legacy display provenance, based only on captured distances
        # and clipping policy, never on current GUI controls.
        result.parameters.update({"color_vmin": float(cast(float, artist.norm.vmin)),
                                  "color_vmax": float(cast(float, artist.norm.vmax)),
                                  "colormap": artist.get_cmap().name, "color_scale_scope": "legacy distance-coloured map only"})
    return figures


def build_spatial_value_map(
    table: pd.DataFrame,
    *,
    value_column: str,
    title: str,
    colorbar_label: str,
    coordinate_unit: str,
    zero_based: bool = False,
    display_clipping: bool = False,
    max_display_points: int = 500_000,
) -> Figure:
    """Plot source cells at real X/Y positions, colored by a scalar result value."""

    required = ["x", "y", value_column]
    absent = [column for column in required if column not in table.columns]
    if absent:
        raise ValueError(f"Spatial result lacks required column(s): {', '.join(absent)}")
    numeric = table[required].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
    finite_rows = numeric.loc[finite]
    if finite_rows.empty:
        raise ValueError("No finite spatial result values are available to plot.")
    values = finite_rows[value_column].to_numpy(dtype=np.float64)
    norm = get_cytomap_norm(values, zero_based=zero_based)
    if display_clipping:
        lower, upper = np.percentile(values, [1, 99])
        norm = get_cytomap_norm(values, vmin=float(lower), vmax=float(upper))
    displayed = finite_rows
    if len(displayed) > max_display_points:
        displayed = displayed.sample(max_display_points, random_state=42)
    display_values = displayed[value_column].to_numpy(dtype=np.float64)
    figure = Figure(figsize=(8, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    artist = axes.scatter(
        displayed["x"],
        displayed["y"],
        c=display_values,
        cmap=get_cytomap_continuous_cmap(),
        norm=norm,
        s=4.0,
        alpha=0.8,
        linewidths=0,
        rasterized=len(displayed) > 50_000,
    )
    unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set_title(title)
    axes.set_xlabel(f"X ({unit})")
    axes.set_ylabel(f"Y ({unit})")
    axes.set_aspect("equal", adjustable="box")
    figure.colorbar(artist, ax=axes, label=colorbar_label)
    return figure
