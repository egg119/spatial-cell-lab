"""TR-Spa-style per-type red KDE maps, retaining true physical intensity scales."""

from __future__ import annotations

from textwrap import fill

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.path import Path
from matplotlib.ticker import ScalarFormatter
from shapely.geometry import MultiPolygon

from spatial_protein_app.models.kernel_density_results import KernelDensityResult
from spatial_protein_app.visualization.polygon_paths import polygon_path


def build_kernel_density_figures(result: KernelDensityResult) -> dict[str, Figure]:
    """One full-width type per row, independent physical intensity colour bars."""
    n = len(result.types)
    columns, rows = 1, n
    fig = Figure(figsize=(9.5, .5 + 5.4 * rows))
    fig.subplots_adjust(left=.12, right=.86, bottom=.55 / fig.get_figheight(),
                        top=1 - .65 / fig.get_figheight(), hspace=.32)
    available = {font.name for font in fontManager.ttflist}
    family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available), "DejaVu Sans")
    font = FontProperties(family=family, size=12)
    cmap = LinearSegmentedColormap.from_list("kde_red",
        ["#ffffff", "#fee0d2", "#fc9272", "#ef3b2c", "#a50f15", "#67000d"]).with_extremes(bad=(.95, .95, .95, 0))
    parts = result.window.geoms if isinstance(result.window, MultiPolygon) else (result.window,)
    clipping = Path.make_compound_path(*(polygon_path(p) for p in parts))
    x0, y0, x1, y1 = result.window.bounds
    step = result.config.grid_step
    xedges = result.x[0] - step / 2 + np.arange(len(result.x) + 1) * step
    yedges = result.y[0] - step / 2 + np.arange(len(result.y) + 1) * step
    scales = []
    for index, label in enumerate(result.types):
        ax = fig.add_subplot(rows, columns, index + 1)
        ax.set_facecolor("#f1f1f1")
        table = result.table.loc[result.table.cell_type.eq(label)]
        values = table.kde_intensity.to_numpy().reshape(len(result.y), len(result.x))
        maximum = float(np.nanmax(values))
        mesh = ax.pcolormesh(xedges, yedges, np.ma.masked_invalid(values), cmap=cmap, vmin=0,
                             vmax=maximum, shading="flat", rasterized=True)
        mesh.set_clip_path(clipping, ax.transData)
        ax.set_title(fill(label, 28), fontproperties=font, parse_math=False)
        ax.set_xlabel("X (µm)", fontsize=11)
        ax.set_ylabel("Y (µm)", fontsize=11)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=10)
        if maximum > 0:
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-3, 4))
            bar = fig.colorbar(mesh, ax=ax, fraction=.045, pad=.04, format=formatter)
            bar.set_label("Density (cells/mm²)", fontsize=10)
            bar.ax.tick_params(labelsize=10)
            bar.ax.yaxis.get_offset_text().set_fontsize(9)
        else:
            # Zero-only swatch: no invented gradient/range for an empty type.
            bar_ax = ax.inset_axes((1.04, 0, .045, 1))
            bar_ax.set_facecolor("white")
            bar_ax.set_xticks([])
            bar_ax.set_yticks([.5], ["0"])
            bar_ax.yaxis.tick_right()
            bar_ax.yaxis.set_label_position("right")
            bar_ax.set_ylabel("Density (cells/mm²)", fontsize=7)
            ax.text(.5, .5, "N=0 in W", transform=ax.transAxes, ha="center", color="#555555", fontsize=9)
        scales.append({"cell_type": label, "vmin": 0, "vmax": maximum})
    fig.suptitle(f"Cell density — {result.parameters['sample_id']} | Gaussian KDE", fontsize=10,
                 y=1 - .08 / fig.get_figheight())
    fig.__dict__["_spatial_plot_style"] = {"version": "kde-red-vertical-v2", "rows": rows, "columns": columns,
        "types": list(result.types), "independent_color_scales": scales, "units": "cells/mm²"}
    return {"kde_density": fig}
