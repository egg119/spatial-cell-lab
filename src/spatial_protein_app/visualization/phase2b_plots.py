"""Reusable scientific figures for density, neighborhood, and colocalization results."""

from __future__ import annotations

from inspect import signature
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

from spatial_protein_app.visualization.cytomap_style import (
    get_cytomap_continuous_cmap,
    get_cytomap_norm,
    get_cytomap_redblue_cmap,
)

ColorScale = Literal["auto", "minmax", "percentile_1_99", "percentile_5_95"]


def display_limits(
    values: np.ndarray,
    scale: ColorScale = "minmax",
    *,
    zero_based: bool = False,
) -> tuple[float, float]:
    """Return finite display-only colour limits without modifying source values."""

    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        raise ValueError("No finite values are available for colour scaling.")
    if scale == "auto":
        norm = get_cytomap_norm(finite, zero_based=zero_based)
        assert norm.vmin is not None and norm.vmax is not None
        return float(norm.vmin), float(norm.vmax)
    if scale == "percentile_1_99":
        lower, upper = np.percentile(finite, [1.0, 99.0])
    elif scale == "percentile_5_95":
        lower, upper = np.percentile(finite, [5.0, 95.0])
    elif scale == "minmax":
        norm = get_cytomap_norm(finite, zero_based=zero_based)
        assert norm.vmin is not None and norm.vmax is not None
        return float(norm.vmin), float(norm.vmax)
    else:
        raise ValueError(f"Unsupported colour scale: {scale}")
    norm = get_cytomap_norm(finite, vmin=float(lower), vmax=float(upper))
    assert norm.vmin is not None and norm.vmax is not None
    return float(norm.vmin), float(norm.vmax)


def build_cell_density_map(
    table: pd.DataFrame,
    *,
    value_column: str,
    title: str,
    colorbar_label: str,
    coordinate_unit: str,
    color_scale: ColorScale = "minmax",
    colormap: str | Colormap | None = None,
    max_display_points: int = 500_000,
) -> Figure:
    """Plot cell-centered counts or densities at their original XY positions."""

    required = ["x", "y", value_column]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"Cell-density table lacks required column(s): {', '.join(missing)}")
    numeric = table[required].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
    finite_rows = numeric.loc[finite]
    if finite_rows.empty:
        raise ValueError(f"No finite {value_column} values are available to plot.")
    values = finite_rows[value_column].to_numpy(dtype=np.float64)
    lower, upper = display_limits(values, color_scale, zero_based=color_scale in {"auto", "minmax"})
    displayed = finite_rows
    if len(displayed) > max_display_points:
        displayed = displayed.sample(max_display_points, random_state=42)
    display_values = displayed[value_column].to_numpy(dtype=np.float64)
    resolved_cmap = get_cytomap_continuous_cmap() if colormap is None or colormap == "cytomap_jet" else colormap
    figure = Figure(figsize=(8, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    artist = axes.scatter(
        displayed["x"],
        displayed["y"],
        c=display_values,
        cmap=resolved_cmap,
        vmin=lower,
        vmax=upper,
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


def build_density_grid_map(
    grid_table: pd.DataFrame,
    *,
    value_column: str,
    title: str,
    colorbar_label: str,
    coordinate_unit: str,
    color_scale: ColorScale = "minmax",
    colormap: str | Colormap | None = None,
) -> Figure:
    """Render a regular XY grid while retaining empty bins as transparent NaN cells."""

    working = grid_table.copy()
    if {"x_min", "x_max"} <= set(working.columns):
        working["_display_center_x"] = (
            pd.to_numeric(working["x_min"], errors="coerce") + pd.to_numeric(working["x_max"], errors="coerce")
        ) / 2.0
    if {"y_min", "y_max"} <= set(working.columns):
        working["_display_center_y"] = (
            pd.to_numeric(working["y_min"], errors="coerce") + pd.to_numeric(working["y_max"], errors="coerce")
        ) / 2.0
    x_column = _first_existing(working, ("center_x", "x_center", "x", "_display_center_x"))
    y_column = _first_existing(working, ("center_y", "y_center", "y", "_display_center_y"))
    required = [x_column, y_column, value_column]
    numeric = working[required].apply(pd.to_numeric, errors="coerce")
    if numeric.empty:
        raise ValueError("The density grid is empty.")
    pivot = numeric.pivot_table(index=y_column, columns=x_column, values=value_column, aggfunc="first", dropna=False)
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)
    values = pivot.to_numpy(dtype=np.float64)
    if not np.isfinite(values).any():
        raise ValueError(f"The density grid has no finite {value_column} values.")
    lower, upper = display_limits(values, color_scale, zero_based=color_scale in {"auto", "minmax"})
    resolved_cmap = get_cytomap_continuous_cmap() if colormap is None or colormap == "cytomap_jet" else colormap
    x_centers = pivot.columns.to_numpy(dtype=np.float64)
    y_centers = pivot.index.to_numpy(dtype=np.float64)
    x_edges = _centers_to_edges(x_centers)
    y_edges = _centers_to_edges(y_centers)
    figure = Figure(figsize=(8, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    artist = axes.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(values),
        shading="flat",
        cmap=resolved_cmap,
        vmin=lower,
        vmax=upper,
        rasterized=values.size > 100_000,
    )
    unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set_title(title)
    axes.set_xlabel(f"X ({unit})")
    axes.set_ylabel(f"Y ({unit})")
    axes.set_aspect("equal", adjustable="box")
    figure.colorbar(artist, ax=axes, label=colorbar_label)
    return figure


def build_value_distribution(
    table: pd.DataFrame,
    *,
    value_column: str,
    title: str,
    x_label: str,
    log_x: bool = False,
    discrete_reference_column: str | None = None,
) -> Figure:
    """Build a compact histogram and boxplot for one finite result column."""

    if value_column not in table.columns:
        raise ValueError(f"Result table does not contain {value_column}.")
    numeric_values = pd.to_numeric(table[value_column], errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(numeric_values)
    values = numeric_values[finite]
    if not len(values):
        raise ValueError(f"No finite {value_column} values are available to plot.")
    figure = Figure(figsize=(8, 5), constrained_layout=True)
    histogram = figure.add_subplot(2, 1, 1)
    boxplot = figure.add_subplot(2, 1, 2)
    if discrete_reference_column is not None:
        if discrete_reference_column not in table.columns:
            raise ValueError(f"Result table does not contain {discrete_reference_column}.")
        reference = pd.to_numeric(table[discrete_reference_column], errors="coerce").to_numpy(dtype=np.float64)
        valid = finite & np.isfinite(reference)
        reference = reference[valid]
        discrete_values = numeric_values[valid]
        integer_reference = np.rint(reference).astype(np.int64)
        if not np.allclose(reference, integer_reference) or np.any(integer_reference < 0):
            raise ValueError("Density-distribution reference values must be non-negative integers.")
        positive = integer_reference > 0
        if value_column == discrete_reference_column:
            value_step = 1.0
        elif np.any(positive):
            value_step = float(np.median(discrete_values[positive] / integer_reference[positive]))
        else:
            value_step = 1.0
        if not np.isfinite(value_step) or value_step <= 0:
            raise ValueError("Could not resolve a positive density increment from the count reference.")
        expected = integer_reference.astype(np.float64) * value_step
        if not np.allclose(discrete_values, expected, rtol=1e-7, atol=1e-10):
            raise ValueError("Displayed density values are not a fixed linear transform of local counts.")
        upper = int(integer_reference.max())
        count_edges = np.arange(-0.5, upper + 1.5, 1.0)
        frequencies, _ = np.histogram(integer_reference, bins=count_edges)
        centers = np.arange(upper + 1, dtype=np.float64) * value_step
        histogram.bar(
            centers,
            frequencies,
            width=value_step,
            align="center",
            color="#2878B5",
            edgecolor="white",
            linewidth=0.5,
        )
        histogram.set_xlim(-0.5 * value_step, (upper + 0.5) * value_step)
    else:
        bins = min(100, max(10, int(np.sqrt(len(values)))))
        histogram.hist(values, bins=bins, color="#2878B5", edgecolor="white", linewidth=0.35)
    histogram.set_title(title)
    histogram.set_xlabel(x_label)
    histogram.set_ylabel("Cell count")
    orientation = {"orientation": "horizontal"} if "orientation" in signature(boxplot.boxplot).parameters else {"vert": False}
    boxplot.boxplot(values, showfliers=True, **orientation)
    boxplot.set_xlabel(x_label)
    boxplot.set_yticks([])
    if log_x:
        # Counts and densities may legitimately be zero.  Symmetric-log keeps
        # zero visible while compressing the positive long tail.
        for axes in (histogram, boxplot):
            axes.set_xscale("symlog", base=10, linthresh=1.0, linscale=1.0)
    return figure


def build_two_population_map(
    population_a: pd.DataFrame,
    population_b: pd.DataFrame,
    *,
    label_a: str,
    label_b: str,
    coordinate_unit: str,
    max_display_points_per_population: int = 250_000,
) -> Figure:
    """Overlay two populations with distinct markers using deterministic display sampling."""

    a = _finite_xy(population_a)
    b = _finite_xy(population_b)
    if a.empty and b.empty:
        raise ValueError("Neither population has finite XY coordinates to plot.")
    if len(a) > max_display_points_per_population:
        a = a.sample(max_display_points_per_population, random_state=42)
    if len(b) > max_display_points_per_population:
        b = b.sample(max_display_points_per_population, random_state=43)
    figure = Figure(figsize=(8, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    if not a.empty:
        axes.scatter(a["x"], a["y"], s=5, marker="o", alpha=0.55, linewidths=0, label=label_a, rasterized=len(a) > 50_000)
    if not b.empty:
        axes.scatter(b["x"], b["y"], s=7, marker="^", alpha=0.55, linewidths=0, label=label_b, rasterized=len(b) > 50_000)
    unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set_title("Spatial distribution of selected populations")
    axes.set_xlabel(f"X ({unit})")
    axes.set_ylabel(f"Y ({unit})")
    axes.set_aspect("equal", adjustable="box")
    axes.legend(loc="best")
    return figure


def build_directional_histograms(
    a_to_b: pd.DataFrame,
    b_to_a: pd.DataFrame,
    *,
    label_a: str,
    label_b: str,
    value_column: str,
    x_label: str,
    log_x: bool = False,
    preserve_zero_on_log: bool = False,
    discrete_integer: bool = False,
) -> Figure:
    """Plot two directional distributions without implying that they are interchangeable."""

    figure = Figure(figsize=(8, 6), constrained_layout=True)
    for number, (table, title, color) in enumerate(
        ((a_to_b, f"{label_a} → {label_b}", "#2878B5"), (b_to_a, f"{label_b} → {label_a}", "#D95F02")),
        start=1,
    ):
        axes = figure.add_subplot(2, 1, number)
        values = pd.to_numeric(table[value_column], errors="coerce").to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        if log_x and preserve_zero_on_log:
            # Neighbor counts legitimately contain zero.  A symmetric-log axis
            # keeps that first bin visible while compressing the long positive
            # tail; the underlying count values remain untouched.
            axes.set_xscale("symlog", base=10, linthresh=1.0, linscale=1.0)
        elif log_x:
            omitted = int((values <= 0).sum())
            values = values[values > 0]
            axes.set_xscale("log")
            if omitted:
                axes.text(0.98, 0.95, f"Zero/non-positive: {omitted} (not shown on log axis)",
                          ha="right", va="top", transform=axes.transAxes, fontsize=8)
        if len(values):
            if discrete_integer:
                integer_values = np.rint(values).astype(np.int64)
                if not np.allclose(values, integer_values) or np.any(integer_values < 0):
                    raise ValueError("Discrete count histograms require non-negative integer values.")
                lower = int(integer_values.min())
                upper = int(integer_values.max())
                # Use one bin per integer for ordinary neighborhood-count ranges.
                # For exceptionally large ranges, aggregate by an integer width
                # so rendering remains bounded while tick labels stay integral.
                bin_width = max(1, int(np.ceil((upper - lower + 1) / 250)))
                edges = np.arange(lower - 0.5, upper + bin_width + 0.5, bin_width)
                frequencies, edges = np.histogram(integer_values, bins=edges)
                centers = (edges[:-1] + edges[1:]) / 2
                axes.bar(
                    centers,
                    frequencies,
                    width=np.diff(edges),
                    align="center",
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                )
                axes.set_xlim(lower - 0.5, upper + 0.5)
                axes.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
            else:
                bins = min(100, max(10, int(np.sqrt(len(values)))))
                histogram_bins = (
                    np.geomspace(values.min() / 1.01, values.max() * 1.01, bins + 1).tolist()
                    if log_x and not preserve_zero_on_log
                    else bins
                )
                axes.hist(values, bins=histogram_bins, color=color, edgecolor="white", linewidth=0.35)
        else:
            axes.text(
                0.5,
                0.5,
                "No positive values" if log_x and not preserve_zero_on_log else "No finite values",
                ha="center",
                va="center",
                transform=axes.transAxes,
            )
        axes.set_title(title)
        axes.set_xlabel(x_label)
        axes.set_ylabel("Cell count")
        axes.yaxis.set_major_locator(MaxNLocator(integer=True))
    return figure


def build_correlation_scatter(
    neighborhoods: pd.DataFrame,
    *,
    a_count_column: str,
    b_count_column: str,
    label_a: str,
    label_b: str,
    pearson_r: float,
    p_value: float,
) -> Figure:
    """Plot grid-neighborhood A/B counts with the reported Pearson statistics."""

    numeric = neighborhoods[[a_count_column, b_count_column]].apply(pd.to_numeric, errors="coerce")
    if "n_cells" in neighborhoods:
        numeric = numeric.loc[pd.to_numeric(neighborhoods["n_cells"], errors="coerce").gt(0)]
    numeric = numeric.loc[np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)]
    figure = Figure(figsize=(7, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    if numeric.empty:
        axes.text(0.5, 0.5, "No finite neighborhood pairs", ha="center", va="center", transform=axes.transAxes)
    else:
        axes.scatter(
            numeric[a_count_column],
            numeric[b_count_column],
            s=8,
            alpha=0.45,
            linewidths=0,
            rasterized=len(numeric) > 50_000,
        )
    r_text = "NaN" if not np.isfinite(pearson_r) else f"{pearson_r:.4g}"
    p_text = "NaN" if not np.isfinite(p_value) else f"{p_value:.4g}"
    axes.set_title(f"Neighborhood count correlation (Pearson r={r_text}, p={p_text})")
    axes.set_xlabel(f"{label_a} count")
    axes.set_ylabel(f"{label_b} count")
    return figure


def build_correlation_heatmap(matrix: pd.DataFrame) -> Figure:
    """Render a labeled population × population correlation matrix on [-1, 1]."""

    if matrix.empty:
        raise ValueError("The correlation matrix is empty.")
    values = matrix.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    figure = Figure(figsize=(7, 6), layout="compressed")
    axes = figure.add_subplot(111)
    artist = axes.imshow(
        np.ma.masked_invalid(values),
        cmap=get_cytomap_redblue_cmap(),
        norm=get_cytomap_norm(values, symmetric=True, vmin=-1.0, vmax=1.0),
        aspect="equal",
    )
    axes.set_xticks(np.arange(len(matrix.columns)), [str(value) for value in matrix.columns],
                   rotation=0 if len(matrix.columns) <= 3 else 45)
    axes.set_yticks(np.arange(len(matrix.index)), [str(value) for value in matrix.index])
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            text = f"{value:.4g}" if np.isfinite(value) else "N/A"
            axes.text(column, row, text, ha="center", va="center",
                      color="white" if np.isfinite(value) and abs(value) > 0.5 else "black", fontsize=9)
    axes.set_title("Pearson Correlation coefficients between cells")
    figure.colorbar(artist, ax=axes, label="Pearson r")
    return figure


def build_neighborhood_composition(
    table: pd.DataFrame,
    population_fraction_columns: dict[str, str],
) -> Figure:
    """Plot median neighborhood fractions with interquartile ranges by population."""

    if not population_fraction_columns:
        raise ValueError("No population fraction columns were selected.")
    labels: list[str] = []
    medians: list[float] = []
    lower_errors: list[float] = []
    upper_errors: list[float] = []
    for label, column in population_fraction_columns.items():
        values = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        labels.append(label)
        if not len(values):
            medians.append(np.nan)
            lower_errors.append(0.0)
            upper_errors.append(0.0)
            continue
        q25, median, q75 = np.percentile(values, [25.0, 50.0, 75.0])
        medians.append(float(median))
        lower_errors.append(float(median - q25))
        upper_errors.append(float(q75 - median))
    figure = Figure(figsize=(8, 5), constrained_layout=True)
    axes = figure.add_subplot(111)
    positions = np.arange(len(labels))
    axes.bar(
        positions,
        medians,
        yerr=np.asarray([lower_errors, upper_errors]),
        color="#3B82B4",
        alpha=0.85,
        capsize=3,
    )
    axes.set_xticks(positions, labels, rotation=35, ha="right")
    axes.set_ylabel("Population fraction")
    axes.set_ylim(bottom=0.0)
    axes.set_title("Neighborhood composition (median and IQR)")
    return figure


def build_selected_neighborhood_map(
    all_cells: pd.DataFrame,
    *,
    center_x: float,
    center_y: float,
    radius: float,
    coordinate_unit: str,
    max_display_points: int = 250_000,
) -> Figure:
    """Show one selected center, its radius circle, and nearby/background cells."""

    cells = _finite_xy(all_cells)
    if cells.empty:
        raise ValueError("No finite XY cells are available for neighborhood inspection.")
    if len(cells) > max_display_points:
        cells = cells.sample(max_display_points, random_state=42)
    distances_squared = (cells["x"].to_numpy() - center_x) ** 2 + (cells["y"].to_numpy() - center_y) ** 2
    inside = distances_squared <= radius**2
    figure = Figure(figsize=(8, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    axes.scatter(
        cells.loc[~inside, "x"],
        cells.loc[~inside, "y"],
        s=3,
        alpha=0.15,
        color="#7F8C8D",
        linewidths=0,
        rasterized=len(cells) > 50_000,
    )
    axes.scatter(cells.loc[inside, "x"], cells.loc[inside, "y"], s=7, alpha=0.7, color="#E67E22", linewidths=0)
    axes.scatter([center_x], [center_y], s=45, marker="x", color="#C0392B", linewidths=1.5, label="Selected center")
    axes.add_patch(Circle((center_x, center_y), radius, fill=False, color="#C0392B", linewidth=1.2, label="Radius"))
    unit = "coordinate units" if coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set_title("Selected neighborhood inspection")
    axes.set_xlabel(f"X ({unit})")
    axes.set_ylabel(f"Y ({unit})")
    axes.set_aspect("equal", adjustable="box")
    axes.legend(loc="best")
    return figure


def _first_existing(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    for column in candidates:
        if column in frame.columns:
            return column
    raise ValueError(f"Grid table requires one of these columns: {', '.join(candidates)}")


def _centers_to_edges(centers: np.ndarray) -> np.ndarray:
    if not len(centers):
        raise ValueError("Grid centers are empty.")
    if len(centers) == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5], dtype=np.float64)
    midpoints = (centers[:-1] + centers[1:]) / 2.0
    return np.concatenate(([centers[0] - (midpoints[0] - centers[0])], midpoints, [centers[-1] + (centers[-1] - midpoints[-1])]))


def _finite_xy(table: pd.DataFrame) -> pd.DataFrame:
    if not {"x", "y"} <= set(table.columns):
        raise ValueError("Population table requires x and y columns.")
    numeric = table[["x", "y"]].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
    return pd.DataFrame(numeric.loc[finite]).copy()
