"""Frozen-Result figure factory for 5.3 cell connections, contacts and k-hop."""

from __future__ import annotations

from inspect import signature
from textwrap import fill
from typing import Any

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch, PathPatch
from matplotlib.ticker import MaxNLocator, PercentFormatter
from shapely import from_wkb
from shapely.geometry import MultiPolygon

from spatial_protein_app.models.cell_connection_results import CellConnectionResult
from spatial_protein_app.visualization.polygon_paths import polygon_path


def _colors(result: CellConnectionResult) -> dict[str, tuple[float, float, float, float]]:
    names = result.hop.types
    cmap = colormaps["tab10" if len(names) <= 10 else "tab20" if len(names) <= 20 else "gist_ncar"]
    return {name: cmap(i if len(names) <= 20 else i / max(1, len(names) - 1)) for i, name in enumerate(names)}


def _samples(result: CellConnectionResult) -> list[str]:
    return list(result.parameters["sample_ids"])


def _axes(result: CellConnectionResult, title: str, *, wide: bool = False) -> tuple[Figure, list[Axes]]:
    samples = _samples(result)
    fig = Figure(figsize=(10 if wide else 9, max(4.5, (6 if wide else 4) * len(samples))), constrained_layout=True)
    axes = [fig.add_subplot(len(samples), 1, i + 1) for i in range(len(samples))]
    fig.suptitle(title, fontsize=12)
    return fig, axes


def build_connection_map(result: CellConnectionResult) -> Figure:
    fig, axes = _axes(result, "Cell connections — spatial graph adjacency, not membrane contact", wide=True)
    colors = _colors(result)
    graph = result.graph
    settings = result.parameters["display"]
    unit = result.parameters["coordinate_unit"]
    unit = "coordinate units" if str(unit).casefold() == "unknown" else unit
    for sample, ax in zip(_samples(result), axes, strict=True):
        nodes = graph.nodes.loc[graph.nodes.sample_id.eq(sample)]
        eligible = nodes.loc[nodes.cell_type.isin(result.parameters["center_types"])]
        selected = set(eligible.node_id)
        edges = graph.edges.loc[graph.edges.sample_id.eq(sample)]
        edges = edges.loc[edges.source.isin(selected) | edges.target.isin(selected)]
        rng = np.random.default_rng(settings["display_seed"])
        if len(nodes) > settings["max_display_nodes"]:
            # Keep at least one of each actual type; sample only the display.
            first = nodes.groupby("cell_type", sort=True).head(1).node_id.to_numpy()[:settings["max_display_nodes"]]
            rest = np.setdiff1d(nodes.node_id.to_numpy(), first)
            take = max(0, settings["max_display_nodes"] - len(first))
            shown = np.sort(np.concatenate((first, rng.choice(rest, size=take, replace=False))))
            nodes = nodes.loc[nodes.node_id.isin(shown)]
            edges = edges.loc[edges.source.isin(shown) & edges.target.isin(shown)]
        if len(edges) > settings["max_display_edges"]:
            edges = edges.iloc[np.sort(rng.choice(len(edges), settings["max_display_edges"], replace=False))]
        xy = graph.nodes[["x", "y"]].to_numpy()
        if len(edges):
            pairs = edges[["source", "target"]].to_numpy(dtype=int)
            collection = LineCollection(xy[pairs], cmap="Greys_r", linewidths=.5, alpha=.65, zorder=1)
            collection.set_array(edges.length.to_numpy())
            all_lengths = graph.edges.loc[graph.edges.sample_id.eq(sample), "length"]
            lo, hi = float(all_lengths.min()), float(all_lengths.max())
            collection.set_clim(lo, hi if hi > lo else lo + max(1., abs(lo) * .01))
            ax.add_collection(collection)
            fig.colorbar(collection, ax=ax, label=f"Graph edge length ({unit})", pad=.02, shrink=.8)
        for cell_type, group in nodes.groupby("cell_type", sort=True):
            center = cell_type in result.parameters["center_types"]
            point_area = settings["point_size"] * min(1., 2000 / max(1, len(nodes)))
            ax.scatter(group.x, group.y, s=point_area if center else point_area * .55,
                color=colors[str(cell_type)], alpha=.9 if center else .3,
                edgecolors="none", zorder=3, rasterized=True)
        wkb = graph.parameters["roi_wkb"].get(sample)
        if wkb:
            geometry = from_wkb(bytes.fromhex(wkb))
            parts = geometry.geoms if isinstance(geometry, MultiPolygon) else (geometry,)
            for part in parts:
                ax.add_patch(PathPatch(polygon_path(part), facecolor="none", edgecolor="#333333", linewidth=.7, zorder=2))
        handles = [Patch(facecolor=colors[t], label=fill(t + (" (context)" if t not in result.parameters["center_types"] else ""), 24))
                   for t in result.hop.types]
        if handles:
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.18, 1), fontsize=8, frameon=False)
        ax.autoscale_view()
        # Keep equal physical scale but give degenerate/collinear point clouds
        # enough empty coordinate space for markers, not a sub-pixel axes strip.
        x_limits, y_limits = ax.get_xlim(), ax.get_ylim()
        dx, dy = np.diff(x_limits)[0], np.diff(y_limits)[0]
        floor = max(dx, dy) * .1
        if dx < floor:
            mid = float(np.mean(x_limits))
            ax.set_xlim(mid - floor / 2, mid + floor / 2)
        if dy < floor:
            mid = float(np.mean(y_limits))
            ax.set_ylim(mid - floor / 2, mid + floor / 2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylabel(f"Y ({unit})")
        if result.parameters.get("invert_y"):
            ax.invert_yaxis()
        method = graph.parameters["method"]
        k = graph.parameters["effective_k_by_sample"].get(sample)
        title = f"Sample: {sample} | {method}" + (f"-union (effective K={k})" if method == "knn" else "")
        ax.set_title(fill(title, 85), fontsize=10)
        note = fill(f"Display: {len(nodes):,}/{int(graph.nodes.sample_id.eq(sample).sum()):,} nodes, "
            f"{len(edges):,} incident edges. Density-scaled markers; deterministic display limits; ALL cells used for statistics.", 105)
        ax.set_xlabel(f"X ({unit})\n{note}", fontsize=8)
    return fig


def build_contact_boxplot(result: CellConnectionResult) -> Figure:
    fig, axes = _axes(result, "Number of Contacts by CellType — graph degree")
    colors = _colors(result)
    for sample, ax in zip(_samples(result), axes, strict=True):
        frame = result.degree_table.loc[result.degree_table.sample_id.eq(sample)]
        types = [t for t in result.parameters["center_types"] if frame.cell_type.eq(t).any()]
        if types:
            values = [frame.loc[frame.cell_type.eq(t), "degree"].to_numpy() for t in types]
            labels: dict[str, Any] = {
                "tick_labels" if "tick_labels" in signature(ax.boxplot).parameters else "labels": [fill(t, 18) for t in types]}
            boxes = ax.boxplot(values, patch_artist=True, showfliers=False, medianprops={"color": "#333333"}, **labels)
            for box, t in zip(boxes["boxes"], types, strict=True):
                box.set_facecolor(colors[t])
                box.set_alpha(.65)
            rng = np.random.default_rng(result.parameters["display"]["display_seed"])
            for i, (t, v) in enumerate(zip(types, values, strict=True)):
                show = v if len(v) <= 250 else v[np.linspace(0, len(v) - 1, 250, dtype=int)]
                ax.scatter(i + 1 + rng.uniform(-.15, .15, len(show)), show, s=3, color=colors[t], alpha=.22, rasterized=True)
        else:
            ax.text(.5, .5, "No selected center cells in ROI", ha="center", transform=ax.transAxes)
        ax.set_title(f"Sample: {sample} | all degrees, including isolated cells (0)", fontsize=10)
        ax.set_ylabel("Number of Contacts (graph degree)")
        ax.set_xlabel("Center CellType\nBoxes: all degrees, 1.5×IQR whiskers; scatter ≤250/type. Full outliers remain in CSV.", fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    return fig


def build_contact_composition(result: CellConnectionResult) -> Figure:
    fig, axes = _axes(result, "Proportion of Contacts — arithmetic mean across non-isolated cells")
    colors = _colors(result)
    for sample, ax in zip(_samples(result), axes, strict=True):
        table = result.contact_summary.loc[result.contact_summary.sample_id.eq(sample)]
        types = [t for t in result.parameters["center_types"] if table.center_type.eq(t).any()]
        if not types:
            ax.text(.5, .5, "No selected center cells in ROI; proportions undefined", ha="center", transform=ax.transAxes)
        bottom = np.zeros(len(types))
        for neighbor in result.hop.types:
            series = table.loc[table.neighbor_type.eq(neighbor)].set_index("center_type").mean_cell_proportion
            values = series.reindex(types).to_numpy()
            ax.bar(np.arange(len(types)), values, bottom=bottom, width=.8, color=colors[neighbor],
                   label=fill(neighbor, 22), edgecolor="white", linewidth=.25)
            bottom += np.nan_to_num(values)  # display stacking only; source NaN is never overwritten.
        for i, center in enumerate(types):
            group = table.loc[table.center_type.eq(center)]
            if not group.empty and not int(group.iloc[0].n_valid_centers):
                ax.text(i, .04, "N/A\nno neighbors", ha="center", fontsize=8)
        ax.set_xticks(range(len(types)), [fill(t, 18) for t in types], rotation=30, fontsize=8)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Mean-cell neighbor proportion (Q)")
        ax.set_xlabel("Center CellType")
        ax.set_title(f"Sample: {sample} | isolated cells excluded from Q; pooled P retained in tables", fontsize=9)
        if result.hop.types:
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8, frameon=False)
    return fig


def build_hop_comparison(result: CellConnectionResult) -> Figure:
    """TR-Spa-style matrices of the existing, unmodified grouped statistics.

    A separate matrix is used for each center type. In particular, displaying
    all center types no longer pools their means into a single curve.
    """
    settings = result.parameters["display"]
    metric = "mean_count" if settings["display_metric"] == "count" else "mean_cell_proportion"
    center = settings["display_center"]
    centers = [center] if center is not None else list(result.parameters["center_types"])
    mode = settings.get("display_mode", "both")  # Older frozen Results remain renderable.
    modes = ("exact", "cumulative") if mode == "both" else (mode,)
    hs = [h for h in result.hop.hops if h <= settings["display_hop"]]
    neighbors = result.hop.types
    # Long biological labels need real space, not a smaller font squeezed
    # into a three-column popup. Short labels retain the reference's 3-wide grid.
    long_labels = any(len(str(value)) > 22 for value in (*centers, *neighbors))
    columns = min(2 if long_labels else 3, max(1, len(centers)))
    rows_per_group = max(1, (len(centers) + columns - 1) // columns)
    rows = max(1, len(_samples(result)) * len(modes) * rows_per_group)
    row_height = max(3.0, 1.8 + .32 * len(neighbors))
    fig = Figure(figsize=(max(6, 5.6 * columns), row_height * rows + .8), constrained_layout=True)
    grid = fig.add_gridspec(rows, columns)
    table = result.hop_summary
    shown = table.loc[table.center_type.isin(centers) & table["mode"].isin(modes) & table.hop.isin(hs)]
    finite = shown[metric].to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    high = max(1., float(finite.max())) if len(finite) else 1.
    norm = Normalize(0, high if metric == "mean_count" else 1.)
    cmap = colormaps["RdBu_r"].with_extremes(bad="#eeeeee")
    matrix_axes: list[Axes] = []
    image = None
    group = 0
    for sample in _samples(result):
        for selected_mode in modes:
            for index, cell_type in enumerate(centers):
                row, column = group * rows_per_group + index // columns, index % columns
                ax = fig.add_subplot(grid[row, column])
                matrix_axes.append(ax)
                subset = table.loc[table.sample_id.eq(sample) & table.center_type.eq(cell_type) & table["mode"].eq(selected_mode)]
                matrix = subset.pivot(index="neighbor_type", columns="hop", values=metric).reindex(index=neighbors, columns=hs)
                values = matrix.to_numpy(dtype=float)
                if not len(neighbors):
                    ax.text(.5, .5, "No selected centers / neighbors", ha="center", transform=ax.transAxes)
                    ax.set_axis_off()
                    continue
                image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
                ax.set_xticks(range(len(hs)), [f"{h}-hop" for h in hs], fontsize=9)
                ax.set_yticks(range(len(neighbors)), [fill(t, 22) for t in neighbors], fontsize=8)
                ax.set_xticks(np.arange(len(hs) + 1) - .5, minor=True)
                ax.set_yticks(np.arange(len(neighbors) + 1) - .5, minor=True)
                ax.grid(which="minor", color="white", linewidth=.7)
                ax.tick_params(which="minor", bottom=False, left=False)
                for (y, x), value in np.ndenumerate(values):
                    label = "N/A" if not np.isfinite(value) else (f"{value:.2f}" if metric == "mean_count" else f"{value:.1%}")
                    rgba = cmap(norm(value)) if np.isfinite(value) else (1., 1., 1., 1.)
                    luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                    ax.text(x, y, label, ha="center", va="center", fontsize=8,
                            color="white" if luminance < .48 else "#202020")
                count = int(subset.n_centers.iloc[0]) if len(subset) else 0
                mode_title = "Exact h-hop" if selected_mode == "exact" else "Cumulative ≤h-hop"
                ax.set_title(f"{fill(str(cell_type), 34)} | N={count:,}\n{sample} · {mode_title}", fontsize=10)
                ax.set_ylabel("Neighbor CellType", fontsize=8)
                ax.set_xlabel("Shortest graph hop (not µm)", fontsize=8)
            group += 1
    label = "Mean distinct neighbors / center" if metric == "mean_count" else "Mean-cell proportion Q (nonempty centers only)"
    fig.suptitle("k-hop neighborhood matrices\n" + label + "; grey N/A ≠ zero", fontsize=11)
    if image is not None:
        fig.colorbar(image, ax=matrix_axes, label=label, fraction=.025, pad=.025, shrink=.9)
    return fig


def build_cell_connection_figures(result: CellConnectionResult) -> dict[str, Figure]:
    return {"cell_connections": build_connection_map(result), "contact_boxplot": build_contact_boxplot(result),
            "contact_composition": build_contact_composition(result), "hop_comparison": build_hop_comparison(result)}
