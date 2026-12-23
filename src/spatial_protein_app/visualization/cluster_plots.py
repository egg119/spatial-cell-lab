"""Static visualisations for K-means results, separate from computations."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

matplotlib.use("Agg")

# CytoMAP Plotting.m:1147 uses scatter(X,Y,5,C,'filled'), a circle with
# SizeData in points squared (not plot MarkerSize). All consumers save this Figure.
KMEANS_POINT_MARKER = "o"
KMEANS_POINT_AREA = 5.0
KMEANS_POINT_ALPHA = 1.0


def build_cluster_scatter(
    frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    cluster_column: str,
    cluster_names: dict[int, str] | None = None,
    coordinate_unit: str | None = None,
    max_display_points: int = 500_000,
) -> Figure:
    """Build an equal-aspect CytoMAP-style point map of cluster numbers."""
    required = [x_column, y_column, cluster_column]
    if any(column not in frame.columns for column in required):
        raise ValueError("Cluster scatter requires mapped coordinate and cluster columns.")
    valid = frame.dropna(subset=required)
    if valid.empty:
        raise ValueError("No labelled points are available for the cluster scatter plot.")
    if len(valid) > max_display_points:
        valid = valid.sample(max_display_points, random_state=42)

    figure = Figure(figsize=(7.5, 6.0), constrained_layout=True)
    axes = figure.add_subplot(111)
    clusters = sorted(int(value) for value in valid[cluster_column].unique())
    numeric_clusters = valid[cluster_column].astype(int)
    cluster_max = clusters[-1]
    if clusters[0] < 0:
        raise ValueError("CytoMAP cluster numbers cannot be negative.")
    jet = colormaps["jet"]
    valid_colors = jet(np.linspace(0.0, 1.0, max(cluster_max, 1)))
    cmap = ListedColormap(np.vstack(([1.0, 1.0, 1.0, 1.0], valid_colors)), name="cytomap_cluster_jet")
    norm = BoundaryNorm(np.arange(-0.5, cluster_max + 1.5, 1.0), cmap.N)
    artist = axes.scatter(
        valid[x_column],
        valid[y_column],
        c=numeric_clusters,
        cmap=cmap,
        norm=norm,
        marker=KMEANS_POINT_MARKER,
        s=KMEANS_POINT_AREA,
        alpha=KMEANS_POINT_ALPHA,
        linewidths=0,
        rasterized=False,
    )
    unit_label = "coordinate units" if not coordinate_unit or coordinate_unit.casefold() == "unknown" else coordinate_unit
    unit_suffix = f" ({unit_label})"
    axes.set(
        xlabel=f"X coordinate{unit_suffix}",
        ylabel=f"Y coordinate{unit_suffix}",
        title="K-means spatial clusters",
    )
    axes.set_aspect("equal", adjustable="box")
    colorbar = figure.colorbar(artist, ax=axes, label="Cluster number")
    if cluster_max <= 10:
        ticks = np.arange(0, cluster_max + 1, dtype=np.int64)
    else:
        ticks = np.unique(np.rint(np.linspace(0, cluster_max, 9)).astype(np.int64))
    colorbar.set_ticks([float(tick) for tick in ticks])
    colorbar.ax.set_yticklabels([str(int(tick)) for tick in ticks])
    _ = cluster_names  # Display names remain available in result tables, not in this numeric map.
    return figure


def build_cluster_feature_heatmap(matrix: pd.DataFrame) -> Figure:
    """Build a cluster-by-feature mean-expression heatmap."""
    if matrix.empty:
        raise ValueError("Cluster feature matrix is empty.")
    figure = Figure(
        figsize=(max(6.0, len(matrix.columns) * 0.8), max(3.5, len(matrix) * 0.7)),
        constrained_layout=True,
    )
    axes = figure.add_subplot(111)
    image = axes.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    axes.set_xticks(np.arange(len(matrix.columns)), labels=matrix.columns, rotation=45, ha="right")
    axes.set_yticks(np.arange(len(matrix.index)), labels=[str(value) for value in matrix.index])
    axes.set(
        xlabel="Original-scale feature",
        ylabel="Cluster",
        title="Cluster × feature mean",
    )
    figure.colorbar(image, ax=axes, label="Mean value")
    return figure
