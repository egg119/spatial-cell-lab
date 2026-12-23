"""Signed B score and honest support masks, built only from a captured result."""

from __future__ import annotations

from copy import deepcopy
from textwrap import fill
from typing import Any

import numpy as np
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
from mpl_toolkits.axes_grid1 import make_axes_locatable

from spatial_protein_app.models.local_association_results import LocalAssociationResult
from spatial_protein_app.visualization.polygon_paths import polygon_path

PLOT_STYLE = {
    "version": "m5b-reference-blue-red-toggle-v4",
    "score_palette": "negative blue / zero white / positive red; symmetric full score range",
    "score_normalization": "symmetric linear color scale; raw log2 scores unchanged",
    "category_palette": {"A": "#1f77b4", "B": "#ff7f0e"},
    "score_interpolation": "bilinear RGBA display only; original grid scores unchanged",
    "layout": "fixed margins and attached score bar; no constrained-layout solver",
    "undefined_display": "#f7f7f7 opaque nearest-cell guard; never filled with zero or interpolated into a valid score",
    "window_display": "white outside W; exact polygon/holes clip retained",
    "reference_limit": "continuous B score bar is not the reference's discrete CellType bar",
}


def _figure(result: LocalAssociationResult, *, support: bool) -> Figure:
    cfg, p = result.config, result.parameters
    spec = p["grid"]
    shape = spec["ny"], spec["nx"]
    score = result.grid.score_log2.to_numpy().reshape(shape)
    in_w = result.grid.component_id.to_numpy().reshape(shape) >= 0
    defined = np.isfinite(score)
    extent = (spec["q0"] * cfg.grid_step, (spec["q0"] + spec["nx"]) * cfg.grid_step,
              spec["r0"] * cfg.grid_step, (spec["r0"] + spec["ny"]) * cfg.grid_step)
    fig = Figure(figsize=(8.2, 6.4))
    enhanced = cfg.enhance_contrast and not support
    style = deepcopy(PLOT_STYLE) | {"layer": "support" if support else "B score", "enhance_contrast": enhanced}
    if enhanced:
        style["score_normalization"] = "symmetric asinh color scale, linear_width=0.25 B-score units; raw log2 scores unchanged"
    elif support:
        style["score_normalization"] = "not applicable; categorical support mask unchanged"
    fig.__dict__["_spatial_plot_style"] = style
    ax = fig.subplots()
    # Stable in short GUI canvases and frozen PNG/SVG exports alike. Keep the
    # bar attached to the equal-aspect data axes without a layout solver.
    fig.subplots_adjust(left=.10, right=.91, bottom=.17, top=.95)
    ax.set_facecolor("white")
    background = np.ones((*shape, 4))
    background[in_w] = [247 / 255, 247 / 255, 247 / 255, 1]
    if support:
        background[in_w] = [.85, .85, .85, 1]
        background[defined] = [.2, .65, .35, 1]
    # RGB(A) uint8 avoids NumPy masked-float fill-value casts in SVG's
    # unsampled-image path; this changes display encoding only, not scores.
    images = [ax.imshow((background * 255).astype(np.uint8), extent=extent, origin="lower", interpolation="none")]
    if not support:
        limit = max(.25, float(np.max(np.abs(score[defined])))) if defined.any() else .25
        # Only blend rendered colors. Do not smooth/recompute the B score grid.
        cmap = LinearSegmentedColormap.from_list("pair_mixing_blue_red",
            ["#00679e", "#5db1d0", "#ffffff", "#e45a53", "#b2182b"], N=257).with_extremes(bad=(0, 0, 0, 0))
        # Keep zero at white and equal-magnitude signs at equal distances from
        # the midpoint. Only color contrast changes: no score clipping, new
        # valid cells, threshold changes or separate positive/negative ranges.
        norm = AsinhNorm(linear_width=.25, vmin=-limit, vmax=limit) if enhanced else Normalize(vmin=-limit, vmax=limit)
        image = ax.imshow(np.ma.masked_invalid(score), extent=extent, origin="lower", interpolation="bilinear",
            interpolation_stage="rgba", cmap=cmap, norm=norm)
        images.append(image)
        # Bilinear antialiasing must not paint a score into an undefined grid
        # cell. This sharp, opaque mask restores those exact cells afterwards.
        guard = np.zeros((*shape, 4), dtype=np.uint8)
        guard[in_w & ~defined] = [247, 247, 247, 255]
        images.append(ax.imshow(guard, extent=extent, origin="lower", interpolation="nearest", zorder=2))
        bar_ax = make_axes_locatable(ax).append_axes("right", size="3.5%", pad=.12)
        bar = fig.colorbar(image, cax=bar_ax)
        bar.set_label("B mixing score" + (" (asinh colors)" if enhanced else "") + "\nlog2[(O+0.5)/(E+0.5)]", fontsize=9)
        bar.ax.tick_params(labelsize=9)
    parts = list(getattr(result.window, "geoms", [result.window]))
    clip = PathPatch(Path.make_compound_path(*(polygon_path(part) for part in parts)), transform=ax.transData)
    for image in images:
        image.set_clip_path(clip)
    for part in parts:
        # Bounds below include every ROI part plus a margin. The outline needs
        # no second axes-clip transform or its frozen-export cache; scientific
        # image layers still retain their exact polygon/holes clipping.
        ax.add_patch(PathPatch(polygon_path(part), facecolor="none", edgecolor="#aaaaaa", lw=.45, zorder=3, clip_on=False))
    handles: list[Any] = []
    cells = result.cells
    budget = int(p["display"]["max_display_cells"])
    if len(cells) > budget:
        # Reserve one cell of each selected type; all scientific values remain full-data.
        first = cells.groupby("cell_type", sort=True).head(1).index.to_numpy()
        remaining = np.setdiff1d(np.arange(len(cells)), first)
        take = max(0, budget - len(first))
        indices = np.sort(np.r_[first, remaining[np.linspace(0, len(remaining) - 1, take, dtype=int)]])
        cells = cells.iloc[indices]
    if not support:
        size = float(p["display"]["point_size"])
        for label, color in ((cfg.type_a, "#1f77b4"), (cfg.type_b, "#ff7f0e")):
            group = cells.loc[cells.cell_type.eq(label)]
            ax.scatter(group.x, group.y, s=size, marker="o", color=color, linewidths=0, alpha=.9, rasterized=True, zorder=4)
            handles.append(Line2D([], [], marker="o", markersize=4, color=color, linestyle="none",
                label=fill(("A: " if label == cfg.type_a else "B: ") + label, 28)))
        handles.append(Patch(facecolor="#f7f7f7", edgecolor="#bbbbbb", linewidth=.5, label="N/A (see Support)"))
    else:
        handles.extend([Patch(facecolor="#33a659", label="Defined score"), Patch(facecolor="#d9d9d9", label="N/A / low support"),
                        Patch(facecolor="white", ec="#aaaaaa", label="Outside W")])
    ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=.88, edgecolor="#eeeeee",
              fontsize=8, title="Support" if support else "CellType (dots)", title_fontsize=9, borderpad=.55)
    unit = str(p["coordinate_unit"])
    unit = "coordinate units" if unit.casefold() == "unknown" else unit
    x0, y0, x1, y1 = result.window.bounds
    margin = max(x1 - x0, y1 - y0) * .02
    ax.set(xlim=(x0 - margin, x1 + margin), ylim=(y0 - margin, y1 + margin), xlabel=f"X ({unit})", ylabel=f"Y ({unit})")
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(.8)
    if p["y_axis_direction"] == "down":
        ax.invert_yaxis()
    ax.set_title(("Local association support" if support else "Local pair mixing") + f" — {p['sample_id']}", fontsize=11, pad=9)
    note = (f"R={cfg.radius:g}, S={cfg.sigma:g}, H={cfg.kernel_radius:g}, step={cfg.grid_step:g} {unit} | "
            f"defined {p['n_defined_centers']:,}/{p['n_in_window_centers']:,} | W: {p['window_source']}")
    if not support:
        note += "\nDots = CellType; background = B score (not significance). N/A remains masked; see Support."
        if len(cells) < len(result.cells):
            note += f"\nShowing {len(cells):,}/{len(result.cells):,} cells; statistics use all."
    fig.supxlabel(note, fontsize=8, y=.015)
    if not support and not defined.any():
        ax.text(.5, .06, "No defined B score at this scale — see Support", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=9, color="#555555", bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
    return fig


def build_local_association_figures(result: LocalAssociationResult) -> dict[str, Figure]:
    return {"local_association_map": _figure(result, support=False), "local_association_support": _figure(result, support=True)}
