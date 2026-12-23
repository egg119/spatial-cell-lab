"""Six M4 figures from one frozen Result, with no re-fitting on export."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from textwrap import fill
from threading import Event

import networkx as nx
import numpy as np
from matplotlib import colormaps
from matplotlib.collections import PatchCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch, PathPatch, Rectangle
from shapely import from_wkb
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.analysis.cell_graph import Progress, check_cancel
from spatial_protein_app.models.neighborhood_interaction_results import CategoryAdjacencyResult, NeighborhoodInteractionResult
from spatial_protein_app.visualization.polygon_paths import polygon_path
from spatial_protein_app.visualization.spatial_colocalization_plots import build_voronoi_cells

CLUSTER_FIGURES = ("neighborhood_spatial", "neighborhood_voronoi", "neighborhood_composition")
NETWORK_FIGURES = ("neighborhood_adjacency", "neighborhood_network", "celltype_network")


def _parts(geometry: BaseGeometry) -> Iterator[Polygon]:
    if isinstance(geometry, Polygon):
        if not geometry.is_empty:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _parts(part)


def display_domain(result: NeighborhoodInteractionResult) -> tuple[BaseGeometry, str]:
    sample = result.parameters["sample_id"]
    wkb = result.graph.parameters["roi_wkb"].get(sample)
    if wkb:
        return from_wkb(bytes.fromhex(wkb)), "Explicit ROI"
    nodes = result.graph.nodes
    lo, hi = nodes[["x", "y"]].min().to_numpy(), nodes[["x", "y"]].max().to_numpy()
    # Zero-width bboxes only receive display padding, not an invented analysis area.
    pad = max(float((hi - lo).max()) * .01, 1.)
    hi = np.where(hi > lo, hi, lo + pad)
    lo = np.where(hi - lo <= pad, lo - pad, lo)
    return box(lo[0], lo[1], hi[0], hi[1]), "Eligible-cell bbox proxy (not Tissue)"


def _palette(result: NeighborhoodInteractionResult) -> tuple[ListedColormap, BoundaryNorm]:
    k = len(result.cluster_summary)
    colors = ["#cccccc"] + [colormaps["tab10" if k <= 10 else "tab20" if k <= 20 else "gist_ncar"](
        i if k <= 20 else i / max(1, k - 1)) for i in range(k)]
    return ListedColormap(colors), BoundaryNorm(np.arange(k + 2) - .5, k + 1)


def _shown(result: NeighborhoodInteractionResult, limit: int) -> np.ndarray:
    nodes = result.labels
    if len(nodes) <= limit:
        return np.arange(len(nodes))
    first = nodes.groupby("neighborhood_id", sort=True).head(1).node_id.to_numpy()[:limit]
    rest = np.setdiff1d(np.arange(len(nodes)), first)
    rng = np.random.default_rng(result.parameters["display"]["seed"])
    return np.sort(np.r_[first, rng.choice(rest, limit - len(first), replace=False)])


def _spatial_base(result: NeighborhoodInteractionResult, title: str) -> tuple[Figure, BaseGeometry]:
    fig = Figure(figsize=(9.5, 7), constrained_layout=True)
    ax = fig.add_subplot(111)
    domain, source = display_domain(result)
    for part in _parts(domain):
        ax.add_patch(PathPatch(polygon_path(part), facecolor="none", edgecolor="#333333", linewidth=.7))
    left, bottom, right, top = domain.bounds
    pad = max(right - left, top - bottom) * .025
    ax.set_xlim(left - pad, right + pad)
    ax.set_ylim(bottom - pad, top + pad)
    ax.set_aspect("equal", adjustable="box")
    if result.parameters["invert_y"]:
        ax.invert_yaxis()
    unit = result.parameters["coordinate_unit"]
    unit = "coordinate units" if str(unit).casefold() == "unknown" else unit
    ax.set_ylabel(f"Y ({unit})")
    ax.set_xlabel(f"X ({unit})\n{source}", fontsize=9)
    ax.set_title(title + f"\nSample: {result.parameters['sample_id']} | cumulative ≤{result.parameters['config']['hop']}-hop", fontsize=11)
    cmap, norm = _palette(result)
    handles = [Patch(facecolor=cmap(norm(i)), label=f"N{i}") for i in range(1, len(result.cluster_summary) + 1)]
    if result.labels.neighborhood_id.eq(0).any():
        handles.append(Patch(facecolor="#cccccc", label="Unassigned (empty neighborhood)"))
    ax.legend(handles=handles, bbox_to_anchor=(1, 1), loc="upper left", frameon=False, fontsize=9)
    return fig, domain


def build_cluster_map(result: NeighborhoodInteractionResult) -> Figure:
    fig, _domain = _spatial_base(result, "Neighborhood cluster spatial map")
    settings = result.parameters["display"]
    ids = _shown(result, settings["max_display_nodes"])
    nodes = result.labels.iloc[ids]
    cmap, norm = _palette(result)
    fig.axes[0].scatter(nodes.x, nodes.y, c=nodes.neighborhood_id, cmap=cmap, norm=norm,
        s=settings["point_size"], linewidths=0, alpha=.85, rasterized=True)
    fig.axes[0].set_xlabel(fig.axes[0].get_xlabel() +
        f"\nDisplay {len(ids):,}/{len(result.labels):,} cells; all eligible cells used for statistics.", fontsize=8)
    return fig


def build_cluster_voronoi(result: NeighborhoodInteractionResult) -> Figure:
    fig, domain = _spatial_base(result, "Neighborhood Voronoi — visualization only")
    ax = fig.axes[0]
    ids = _shown(result, result.parameters["display"]["max_voronoi_nodes"])
    nodes = result.labels.iloc[ids]
    cmap, norm = _palette(result)
    patches, colors = [], []
    unavailable = 0
    # Separate islands cannot inherit another island's Voronoi labels.
    for island in _parts(domain):
        mask = np.array([island.covers(Point(x, y)) for x, y in nodes[["x", "y"]].to_numpy()])
        selected = nodes.loc[mask]
        try:
            coordinates = selected[["x", "y"]].to_numpy()
            if not len(coordinates) or len(np.unique(coordinates, axis=0)) != len(coordinates):
                raise ValueError("No unique preview coordinates in this island")
            # Exterior guards make every REAL seed's region finite even when
            # the ROI extends far beyond the cell bbox or cells are collinear.
            # They are >4 domain spans away, cannot win within the ROI, are
            # discarded, and NEVER enter graph/statistics/labels/CSV.
            x0, y0, x1, y1 = island.bounds
            span = max(x1 - x0, y1 - y0)
            guards = np.array([[x0-4*span, y0-4*span], [x1+4*span, y0-4*span],
                               [x1+4*span, y1+4*span], [x0-4*span, y1+4*span]])
            cells = build_voronoi_cells(np.vstack((coordinates, guards)), island)[:len(coordinates)]
        except ValueError:
            unavailable += 1
            ax.scatter(selected.x, selected.y, c=selected.neighborhood_id, cmap=cmap, norm=norm, s=5, linewidths=0)
            continue
        for cell, label in zip(cells, selected.neighborhood_id, strict=True):
            for part in _parts(cell):
                patches.append(PathPatch(polygon_path(part)))
                colors.append(cmap(norm(label)))
    ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="#555555", linewidths=.25, alpha=.65,
                                     rasterized=len(patches) > 10_000))
    caption = f"Display {len(nodes):,}/{len(result.labels):,} cells"
    if len(nodes) < len(result.labels):
        caption += "; deterministic sampled Voronoi PREVIEW, not full tessellation"
    if unavailable:
        caption += f"; {unavailable} degenerate/empty islands: cell-position fallback, no invented polygons"
    ax.set_xlabel(ax.get_xlabel() + "\n" + fill(caption, 95), fontsize=8)
    fig.set_label("neighborhood_voronoi_preview" if len(nodes) < len(result.labels) else "neighborhood_voronoi")
    return fig


def build_composition_heatmap(result: NeighborhoodInteractionResult) -> Figure:
    table = result.composition_zscore
    fig = Figure(figsize=(max(8, len(table.columns) * .5 + 2), max(4, len(table) * .45 + 2)), constrained_layout=True)
    ax = fig.add_subplot(111)
    extent = max(1., float(np.abs(table.to_numpy()).max()))
    image = ax.imshow(table.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-extent, vmax=extent)
    ax.set_xticks(range(len(table.columns)), [fill(str(t), 20) for t in table.columns], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(table)), table.index)
    ax.set_xlabel("CellType")
    ax.set_ylabel("Neighborhood")
    ax.set_title(f"Neighborhood × CellType composition | {result.parameters['sample_id']}\n"
                 "Display z-score across cluster means; raw proportions exported", fontsize=11)
    if table.size <= 200:
        for (y, x), value in np.ndenumerate(table.to_numpy()):
            ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > extent * .65 else "#222222")
    fig.colorbar(image, ax=ax, label="Composition z-score\n(across cluster means)")
    return fig


def build_adjacency_heatmap(result: NeighborhoodInteractionResult) -> Figure:
    table = result.neighborhood_adjacency.score
    fig = Figure(figsize=(7.5, 6.5), constrained_layout=True)
    ax = fig.add_subplot(111)
    values = table.to_numpy()
    finite = values[np.isfinite(values)]
    extent = max(1., float(np.abs(finite).max())) if len(finite) else 1.
    image = ax.imshow(np.ma.masked_invalid(values), cmap=colormaps["RdBu_r"].with_extremes(bad="#eeeeee"),
                      norm=TwoSlopeNorm(0, -extent, extent))
    for (y, x), value in np.ndenumerate(values):
        if x > y:
            ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor="white", edgecolor="none"))
        else:
            label = f"{value:.2f}" if np.isfinite(value) else "N/A"
            ax.text(x, y, label, ha="center", va="center", fontsize=9,
                    color="white" if np.isfinite(value) and abs(value) > extent * .65 else "#222222")
    ax.set_xticks(range(len(table)), table.columns)
    ax.set_yticks(range(len(table)), table.index)
    ax.set_xlabel("Neighborhood ID")
    ax.set_ylabel("Neighborhood ID")
    ax.set_title("Neighborhood adjacency — descriptive stub baseline\n"
                 f"{result.parameters['sample_id']} | lower triangle incl. within-category; grey E=0 is N/A", fontsize=10)
    fig.colorbar(image, ax=ax, label="log2((O+0.5)/(E+0.5))\nDescriptive; NOT significance")
    return fig


def build_category_network(result: NeighborhoodInteractionResult, *, celltype: bool = False) -> Figure:
    summary: CategoryAdjacencyResult = result.celltype_adjacency if celltype else result.neighborhood_adjacency
    fig = Figure(figsize=(9, 7.5), constrained_layout=True)
    ax = fig.add_subplot(111)
    graph = nx.Graph()
    for row in summary.nodes.itertuples():
        graph.add_node(row.category, n_cells=row.n_cells)
    edges = summary.pairs.loc[summary.pairs.category_i.ne(summary.pairs.category_j) & summary.pairs.observed.gt(0)]
    for row in edges.itertuples():
        graph.add_edge(row.category_i, row.category_j, observed=row.observed, score=row.score)
    # Geometry is deliberately independent of physical X/Y or score signs.
    positions = nx.spring_layout(graph, seed=result.parameters["display"]["seed"], weight="observed")
    sizes = [550 + 2200 * graph.nodes[n]["n_cells"] / max(1, int(summary.nodes.n_cells.max())) for n in graph.nodes]
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_size=sizes, node_color="#b9dce4", edgecolors="#709eaa", alpha=.85)
    nx.draw_networkx_labels(graph, positions, ax=ax, labels={n: fill(str(n), 21) for n in graph.nodes}, font_size=9)
    scores = edges.score.to_numpy(dtype=float)
    finite = scores[np.isfinite(scores)]
    extent = max(1., float(np.abs(finite).max())) if len(finite) else 1.
    norm = TwoSlopeNorm(0, -extent, extent)
    cmap = colormaps["RdBu_r"]
    if len(edges):
        widths = .6 + 4 * np.sqrt(edges.observed.to_numpy() / edges.observed.max())
        nx.draw_networkx_edges(graph, positions, ax=ax,
            edgelist=list(zip(edges.category_i, edges.category_j, strict=True)), width=widths.tolist(),
            edge_color=[cmap(norm(s)) if np.isfinite(s) else "#bbbbbb" for s in scores], alpha=.8)
    from matplotlib.cm import ScalarMappable
    fig.colorbar(ScalarMappable(norm, cmap), ax=ax, shrink=.7,
                 label="log2((O+0.5)/(E+0.5))\nDescriptive; no significance test")
    title = "CellType interaction network" if celltype else "Neighborhood interaction network"
    ax.set_title(title + f"\nSample: {result.parameters['sample_id']}", fontsize=12)
    ax.set_xlabel("Layout, NOT tissue coordinates. Node area: cell count; edge width: √observed edge count.\n"
                  "Only observed cross-category edges drawn; within-category counts retained in CSV.", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.margins(.25)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


def build_neighborhood_interaction_figures(result: NeighborhoodInteractionResult, *, cancel_event: Event | None = None,
                                          progress: Progress | None = None,
                                          keys: tuple[str, ...] | None = None) -> dict[str, Figure]:
    builders: dict[str, Callable[[NeighborhoodInteractionResult], Figure]] = {
        "neighborhood_spatial": build_cluster_map, "neighborhood_voronoi": build_cluster_voronoi,
        "neighborhood_composition": build_composition_heatmap, "neighborhood_adjacency": build_adjacency_heatmap,
        "neighborhood_network": build_category_network,
        "celltype_network": lambda r: build_category_network(r, celltype=True)}
    if keys is not None:
        builders = {key: builders[key] for key in keys}
    figures = {}
    for index, (key, build) in enumerate(builders.items()):
        check_cancel(cancel_event, None)
        figures[key] = build(result)
        if progress:
            progress(int((index + 1) / len(builders) * 100), f"Building {key}")
    check_cancel(cancel_event, None)
    return figures
