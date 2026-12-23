"""Both M5A figures from one frozen result, including holes and undefined scores."""

from __future__ import annotations

from textwrap import fill

import numpy as np
from matplotlib import colormaps
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Patch, PathPatch, Rectangle
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.grid_cooccurrence_results import GridCooccurrenceResult
from spatial_protein_app.visualization.polygon_paths import polygon_path


def _polygons(geometry: BaseGeometry) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [geometry]
    return [p for part in getattr(geometry, "geoms", ()) for p in _polygons(part)]


def build_grid_map(result: GridCooccurrenceResult) -> Figure:
    types = result.types
    cmap = colormaps["tab10" if len(types) <= 10 else "tab20" if len(types) <= 20 else "gist_ncar"]
    colors = {t: cmap(i if len(types) <= 20 else i / max(1, len(types) - 1)) for i, t in enumerate(types)}
    fig = Figure(figsize=(11, max(6, min(12, len(types) * .24))), layout="constrained")
    ax, legend_ax = fig.subplots(1, 2, gridspec_kw={"width_ratios": [4, max(1.6, len(types) * .055)]})
    legend_ax.set_axis_off()
    patches, faces = [], []
    for geometry, dominant in zip(result.geometries, result.grids.dominant_cell_type, strict=True):
        for polygon in _polygons(geometry):
            patches.append(PathPatch(polygon_path(polygon)))
            color = colors[dominant] if dominant else (.8, .8, .8, 1.)
            faces.append((*color[:3], .20 if dominant else .10))
    ax.add_collection(PatchCollection(patches, facecolors=faces, edgecolors="#777777", linewidths=.5, zorder=1))
    cells = result.cells
    budget = int(result.parameters["display"]["max_display_cells"])
    # Keep one real dot per nonempty type, then deterministic evenly spaced rows.
    if len(cells) > budget:
        first = cells.groupby("cell_type", sort=True).head(1).index.to_numpy()
        remaining = np.setdiff1d(np.arange(len(cells)), first)
        take = min(len(remaining), max(0, budget - len(first)))
        indices = np.sort(np.concatenate([first, remaining[np.linspace(0, len(remaining) - 1, take, dtype=int)]]))
        cells = cells.iloc[indices]
    for cell_type, group in cells.groupby("cell_type", sort=True):
        ax.scatter(group.x, group.y, color=colors[str(cell_type)], s=result.parameters["display"]["point_size"],
                   linewidths=0, alpha=.95, rasterized=True, zorder=3)
    for polygon in _polygons(result.window):
        ax.add_patch(PathPatch(polygon_path(polygon), facecolor="none", edgecolor="#222222", linewidth=.8, zorder=2))
    unit = str(result.parameters["coordinate_unit"])
    unit = "coordinate units" if unit.casefold() == "unknown" else unit
    ax.set_xlabel(f"X ({unit})")
    ax.set_ylabel(f"Y ({unit})")
    x0, y0, x1, y1 = result.window.bounds
    margin = max(x1 - x0, y1 - y0) * .025
    ax.set_xlim(x0 - margin, x1 + margin)
    ax.set_ylim(y0 - margin, y1 + margin)
    if result.parameters["y_axis_direction"] == "down":
        ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    handles = [Patch(facecolor=colors[t], label=fill(t, 25)) for t in types]
    handles.append(Patch(facecolor="#eeeeee", edgecolor="#777777", label="Empty observed grid"))
    legend_ax.legend(handles=handles, title="CellType (dots / dominant grid fill)", loc="upper left", frameon=False,
                     fontsize=8, title_fontsize=9, ncol=max(1, (len(types) + 19) // 20))
    fig.suptitle(f"Grid cooccurrence — {result.parameters['sample_id']}\n"
        f"{result.parameters['grid_shape']} | side = {result.parameters['side_length']:g} {unit}", fontsize=12)
    fig.supxlabel(f"Window: {result.parameters['window_source']}; {len(result.grids):,} grids. "
        f"Showing {len(cells):,}/{len(result.cells):,} cells; all cells used in statistics/CSV.\n"
        "Fill = dominant selected type (alphabetical ties), not a correlation value.", fontsize=8)
    return fig


def build_grid_matrix(result: GridCooccurrenceResult) -> Figure:
    n = len(result.types)
    fig = Figure(figsize=(max(8, n * .42 + 3), max(6, n * .4 + 2.5)), layout="constrained")
    ax = fig.subplots()
    z = result.z_matrix.to_numpy(dtype=float)
    lower = np.tril(np.ones_like(z, dtype=bool), k=-1)
    values = z[lower & np.isfinite(z)]
    limit = max(1., float(np.max(abs(values)))) if len(values) else 1.
    shown = np.ma.array(z, mask=~lower | ~np.isfinite(z))
    cmap = colormaps["RdBu_r"].with_extremes(bad="#eeeeee")
    image = ax.imshow(shown, cmap=cmap, vmin=-limit, vmax=limit, interpolation="none", aspect="auto")
    for i in range(n):
        for j in range(n):
            if not lower[i, j]:
                # Upper triangle is visually blank, different from undefined lower entries.
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="white", edgecolor="none"))
            elif n <= 20:
                value = z[i, j]
                ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "N/A", ha="center", va="center", fontsize=8,
                        color="white" if np.isfinite(value) and abs(value) > limit * .65 else "#222222")
    labels = [fill(t, 24) for t in result.types]
    ax.set_xticks(np.arange(n), labels, rotation=45, ha="right", fontsize=9)
    # Keep Y labels on one line: wrapping a name can overlap the next row in a
    # short embedded canvas. X labels can wrap safely below the matrix.
    ax.set_yticks(np.arange(n), result.types, fontsize=9)
    ax.set_xlim(-.5, n - .5)
    ax.set_ylim(n - .5, -.5)
    ax.set_xlabel("CellType")
    ax.set_ylabel("CellType")
    fig.colorbar(image, ax=ax, shrink=.8, label="Cooccurrence Z (exact random-label null)")
    ax.set_title(f"Cooccurrence Z — {result.parameters['sample_id']}\n"
        "Exact random-label null moments; not Pearson r", fontsize=12)
    fig.supxlabel("Gray = undefined (zero null variance / insufficient cells); diagonal exported in pair CSV.\n"
        "Full symmetric scale, no clipping. Descriptive only; global labels may confound tissue nonstationarity.", fontsize=8)
    if n == 1:
        ax.text(0, 0, "Select ≥2 CellTypes\nfor off-diagonal entries", ha="center", va="center", fontsize=10)
    return fig


def build_grid_cooccurrence_figures(result: GridCooccurrenceResult) -> dict[str, Figure]:
    return {"grid_cooccurrence_map": build_grid_map(result), "grid_cooccurrence_matrix": build_grid_matrix(result)}
