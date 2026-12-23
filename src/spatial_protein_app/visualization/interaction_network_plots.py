"""Consistently colored Region map, matrix, DB, and network renderers."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure

from spatial_protein_app.models.interaction_network_results import InteractionNetworkResult
from spatial_protein_app.visualization.cytomap_style import (
    get_cytomap_norm,
    get_cytomap_redblue_cmap,
    get_cytomap_region_palette,
)


def cytomap_region_palette(n_regions: int) -> dict[str, str]:
    """Return CytoMAP-style ``jet(K+1)`` colors with empty R0 forced white."""

    return get_cytomap_region_palette(n_regions)


def region_color_map(region_labels: list[str]) -> dict[str, str]:
    """Compatibility wrapper returning the dedicated CytoMAP Region palette."""

    if not region_labels or any(not label.startswith("R") or not label[1:].isdigit() for label in region_labels):
        raise ValueError("Region labels must use R0..RK notation for CytoMAP colors.")
    numeric_labels = sorted(int(label[1:]) for label in region_labels)
    n_regions = max(numeric_labels)
    if n_regions < 1 or numeric_labels != list(range(numeric_labels[0], n_regions + 1)):
        raise ValueError("Actual Region labels must be consecutive through RK.")
    return cytomap_region_palette(n_regions)


def cytomap_redblue_colormap() -> LinearSegmentedColormap:
    """Return the dedicated low-blue, mid-white, high-red CytoMAP heatmap palette."""

    return get_cytomap_redblue_cmap()


def cytomap_edge_widths(edge_weights: np.ndarray) -> np.ndarray:
    """Map retained percentages to visible, relative CytoMAP-style line widths."""

    weights: np.ndarray = np.abs(np.asarray(edge_weights, dtype=np.float64))
    if weights.ndim != 1 or not np.isfinite(weights).all():
        raise ValueError("Network edge weights must be a finite one-dimensional array.")
    if not len(weights):
        return weights.copy()
    shifted = weights - weights.min()
    denominator = float(shifted.max())
    if denominator <= np.finfo(np.float64).eps:
        return np.full(len(weights), 0.4, dtype=np.float64)
    widths: np.ndarray = 6.7 * shifted / denominator + 0.4
    return widths


def cytomap_network_node_colors(region_ids: list[str], colors: dict[str, str]) -> list[str]:
    """Return CytoMAP-like node colors without changing Region-map colors."""

    fixed_colors = {
        "R0": "#FFFFFF",
        "R1": "#00FFFF",
        "R2": "#FFFF00",
        "R3": "#FF0000",
    }
    return [fixed_colors.get(region_id, colors[region_id]) for region_id in region_ids]


def build_region_spatial_map(
    assignments: pd.DataFrame,
    *,
    grid_spacing: float,
    colors: dict[str, str],
    sample_name: str,
) -> Figure:
    """Render regular grid neighborhoods as colored square Region cells."""

    required = {"center_x", "center_y", "region_id"}
    if not required <= set(assignments.columns) or assignments.empty:
        raise ValueError("Region map requires non-empty center_x, center_y, and region_id columns.")
    x_values = np.sort(assignments["center_x"].astype(float).unique())
    y_values = np.sort(assignments["center_y"].astype(float).unique())
    x_lookup = {float(value): index for index, value in enumerate(x_values)}
    y_lookup = {float(value): index for index, value in enumerate(y_values)}
    labels = list(colors)
    label_lookup = {label: index for index, label in enumerate(labels)}
    grid = np.full((len(y_values), len(x_values)), np.nan, dtype=np.float64)
    center_x = pd.to_numeric(assignments["center_x"], errors="coerce").to_numpy(dtype=np.float64)
    center_y = pd.to_numeric(assignments["center_y"], errors="coerce").to_numpy(dtype=np.float64)
    region_ids = assignments["region_id"].astype(str).to_numpy()
    for x_value, y_value, region_id in zip(center_x, center_y, region_ids, strict=True):
        grid[y_lookup[float(y_value)], x_lookup[float(x_value)]] = label_lookup[str(region_id)]
    figure = Figure(figsize=(8, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    cmap = ListedColormap([colors[label] for label in labels])
    norm = BoundaryNorm(np.arange(-0.5, len(labels) + 0.5), len(labels))
    extent = (
        float(x_values.min() - grid_spacing / 2),
        float(x_values.max() + grid_spacing / 2),
        float(y_values.min() - grid_spacing / 2),
        float(y_values.max() + grid_spacing / 2),
    )
    artist = axes.imshow(np.ma.masked_invalid(grid), origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="none")
    colorbar = figure.colorbar(artist, ax=axes, ticks=np.arange(len(labels)))
    colorbar.ax.set_yticklabels([str(index) for index in range(len(labels))])
    axes.set_title(sample_name)
    axes.set_xlabel("X")
    axes.set_ylabel("Y")
    axes.set_aspect("equal", adjustable="box")
    return figure


def build_region_point_map(
    cells: pd.DataFrame,
    *,
    colors: dict[str, str],
) -> Figure:
    """Render real input cells colored by their visualization-only Region assignment."""

    required = {"x", "y", "display_region_id"}
    if not required <= set(cells.columns) or cells.empty:
        raise ValueError("Region point map requires non-empty x, y, and display_region_id columns.")
    labels = list(colors)
    label_lookup = {label: index for index, label in enumerate(labels)}
    region_ids = cells["display_region_id"].astype(str)
    unknown = sorted(set(region_ids) - set(labels))
    if unknown:
        raise ValueError(f"Region point map contains unknown labels: {', '.join(unknown)}.")
    x = pd.to_numeric(cells["x"], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(cells["y"], errors="coerce").to_numpy(dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Region point map coordinates must all be finite.")
    codes = region_ids.map(label_lookup).to_numpy(dtype=np.int64)
    cmap = ListedColormap([colors[label] for label in labels])
    norm = BoundaryNorm(np.arange(-0.5, len(labels) + 0.5), len(labels))
    figure = Figure(figsize=(7.2, 6.0), constrained_layout=True, facecolor="white")
    axes = figure.add_subplot(111)
    artist = axes.scatter(
        x,
        y,
        c=codes,
        cmap=cmap,
        norm=norm,
        s=6,
        marker="o",
        linewidths=0,
        alpha=0.95,
        rasterized=len(cells) > 100_000,
    )
    colorbar = figure.colorbar(artist, ax=axes, ticks=np.arange(len(labels)), fraction=0.035, pad=0.025)
    colorbar.ax.set_yticklabels([str(index) for index in range(len(labels))])
    colorbar.set_label("Region")
    axes.set_title("All Cells")
    axes.set_xlabel("X")
    axes.set_ylabel("Y")
    axes.set_aspect("equal", adjustable="box")
    axes.set_facecolor("white")
    return figure


def build_davies_bouldin_plot(scores: pd.DataFrame, *, selected_region_number: int) -> Figure:
    """Plot finite Davies–Bouldin scores with the selected K highlighted."""

    required = {"region_number", "davies_bouldin_score"}
    if not required <= set(scores.columns):
        raise ValueError("Davies–Bouldin table is missing required columns.")
    numeric = scores[["region_number", "davies_bouldin_score"]].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
    figure = Figure(figsize=(8, 5), constrained_layout=True)
    axes = figure.add_subplot(111)
    if finite.any():
        axes.plot(
            numeric.loc[finite, "region_number"],
            numeric.loc[finite, "davies_bouldin_score"],
            marker="o",
            markersize=4,
            linewidth=1.3,
        )
    else:
        axes.text(0.5, 0.5, "Davies–Bouldin score not applicable", ha="center", va="center", transform=axes.transAxes)
    axes.axvline(selected_region_number, color="#C0392B", linestyle="--", linewidth=1.1, label="Selected Regions")
    axes.set_title("Davies–Bouldin Region selection")
    axes.set_xlabel("Number of Regions")
    axes.set_ylabel("Davies–Bouldin score (lower is better)")
    axes.grid(alpha=0.2)
    axes.legend(loc="best")
    return figure


def build_interaction_matrix_heatmap(
    interaction_percentage: pd.DataFrame,
    *,
    sample_name: str,
) -> Figure:
    """Render the unsymmetrized directional percentage matrix."""

    if interaction_percentage.empty:
        raise ValueError("Interaction percentage matrix is empty.")
    labels = [str(label) for label in interaction_percentage.index]
    if labels != [str(label) for label in interaction_percentage.columns]:
        raise ValueError("Interaction matrix row and column labels differ.")
    values = interaction_percentage.to_numpy(dtype=np.float64)
    finite_values = values[np.isfinite(values)]
    if not len(finite_values):
        raise ValueError("Interaction percentage matrix has no finite values.")
    vmin = float(finite_values.min())
    vmax = float(finite_values.max())
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0
    cmap = cytomap_redblue_colormap()
    norm = get_cytomap_norm(values, vmin=vmin, vmax=vmax)
    figure = Figure(figsize=(7, 6), constrained_layout=True)
    axes = figure.add_subplot(111)
    artist = axes.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="equal")
    axes.set_xticks(np.arange(len(labels)), labels)
    axes.set_yticks(np.arange(len(labels)), labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = values[row, column]
            if np.isfinite(value):
                red, green, blue, _ = cmap(norm(value))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                text_color = "black" if luminance > 0.55 else "white"
                axes.text(column, row, f"{value:.4g}", ha="center", va="center", color=text_color, fontsize=8)
    axes.set_title(sample_name.replace("_", ""))
    axes.set_xlabel("Region #")
    axes.set_ylabel("Region #")
    figure.colorbar(artist, ax=axes)
    return figure


def build_region_network(
    region_summary: pd.DataFrame,
    network_edges: pd.DataFrame,
    *,
    colors: dict[str, str],
    layout_seed: int,
    sample_name: str,
    threshold_pct: float,
) -> Figure:
    """Draw one node per Region and one lower-triangle thresholded edge per pair."""

    if not {"region_id", "n_neighborhoods"} <= set(region_summary.columns):
        raise ValueError("Region summary requires region_id and n_neighborhoods columns.")
    graph = nx.Graph()
    region_ids = region_summary["region_id"].astype(str).tolist()
    region_counts = pd.to_numeric(region_summary["n_neighborhoods"], errors="coerce").to_numpy(dtype=np.int64)
    for region_id, count in zip(region_ids, region_counts, strict=True):
        graph.add_node(region_id, n_neighborhoods=int(count))
    edge_a = network_edges.get("region_a", pd.Series(dtype=str)).astype(str).tolist()
    edge_b = network_edges.get("region_b", pd.Series(dtype=str)).astype(str).tolist()
    edge_weight = pd.to_numeric(
        network_edges.get("interaction_pct", pd.Series(dtype=float)), errors="coerce"
    ).to_numpy(dtype=np.float64)
    for left, right, weight in zip(edge_a, edge_b, edge_weight, strict=True):
        graph.add_edge(left, right, weight=float(weight))
    if not graph.nodes:
        raise ValueError("Region network has no nodes.")
    positions = nx.spring_layout(
        graph,
        seed=layout_seed,
        weight=None,
        k=1.5,
        iterations=100,
        scale=1.0,
        center=(0.0, 0.0),
    )
    positions = _square_normalized_layout(positions)
    counts = np.asarray([graph.nodes[node]["n_neighborhoods"] for node in graph.nodes], dtype=np.float64)
    maximum_count = max(1.0, float(counts.max()))
    # Statistics.m:1138 sets GraphPlot MarkerSize (length), not scatter area.
    node_sizes = np.square(1.0 + 50.0 * counts / maximum_count)
    edge_weights = np.asarray([graph.edges[edge]["weight"] for edge in graph.edges], dtype=np.float64)
    edge_widths = cytomap_edge_widths(edge_weights).tolist()
    figure = Figure(figsize=(6.4, 5.4), facecolor="white")
    axes = figure.add_axes((0.08, 0.25, 0.84, 0.66))
    if graph.edges:
        nx.draw_networkx_edges(
            graph,
            positions,
            width=edge_widths,
            alpha=0.55,
            edge_color="#D3D3D3",
            ax=axes,
        )
    nodes = nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=node_sizes.tolist(),
        node_color=cytomap_network_node_colors([str(node) for node in graph.nodes], colors),
        edgecolors="#555555",
        linewidths=0.7,
        ax=axes,
    )
    # Marker radii are screen-space points; axes bounds describe center positions.
    # Keep large nodes whole even when Qt gives the figure a short viewport.
    nodes.set_clip_on(False)
    for node, area in zip(graph.nodes, node_sizes, strict=True):
        axes.annotate(str(node), tuple(positions[node]), xytext=(8, 0) if area < 400 else (0, 0),
                      textcoords="offset points", ha="left" if area < 400 else "center",
                      va="center", fontsize=9)
    axes.set_title("Region Interaction Network")
    axes.set_xlim(-1.0, 1.0)
    axes.set_ylim(-1.0, 1.0)
    axes.set_aspect("equal", adjustable="box")
    figure.text(
        0.06,
        0.035,
        "\n".join(
            (
                f"Sample: {sample_name}",
                "Node Color = Region",
                "Node Size = Number of elements/neighborhoods in region",
                "Line Thickness = Percentage of shared border",
                f"Line = lower half of matrix above percent overlap threshold: {threshold_pct:g}%",
            )
        ),
        fontsize=8,
        color="#555555",
        ha="left",
        va="bottom",
    )
    axes.set_axis_off()
    return figure


def _square_normalized_layout(positions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Center force positions without distorting their relative aspect ratio."""

    nodes = list(positions)
    values = np.asarray([positions[node] for node in nodes], dtype=np.float64)
    values -= values.mean(axis=0, keepdims=True)
    span = float(np.max(np.abs(values)))
    if span > np.finfo(np.float64).eps:
        values *= 0.82 / span
    return {node: values[index] for index, node in enumerate(nodes)}


def build_interaction_figures(
    result: InteractionNetworkResult,
    *,
    coordinate_unit: str,
) -> dict[str, Figure]:
    """Build primary Region figures plus the secondary raster debug view."""

    _ = coordinate_unit
    labels = [str(label) for label in result.interaction_percentage.index]
    colors = region_color_map(labels)
    sample_name = str(result.parameters["sample"])
    return {
        "region_point_map": build_region_point_map(
            result.cell_display_regions,
            colors=colors,
        ),
        "region_raster_map_debug": build_region_spatial_map(
            result.region_assignments,
            grid_spacing=float(result.parameters["grid_spacing"]),
            colors=colors,
            sample_name=sample_name,
        ),
        "davies_bouldin": build_davies_bouldin_plot(
            result.davies_bouldin,
            selected_region_number=int(result.parameters["selected_region_number"]),
        ),
        "interaction_matrix": build_interaction_matrix_heatmap(
            result.interaction_percentage,
            sample_name=sample_name,
        ),
        "region_network": build_region_network(
            result.region_summary,
            result.network_edges,
            colors=colors,
            layout_seed=int(result.parameters["layout_seed"]),
            sample_name=sample_name,
            threshold_pct=float(result.parameters["edge_threshold"]),
        ),
    }
