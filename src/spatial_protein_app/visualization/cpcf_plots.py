"""Aligned n×n CPCF plots with the user's fixed 0–7 display scale."""

from __future__ import annotations

from textwrap import fill

import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager

from spatial_protein_app.models.cpcf_results import CPCFResult
from spatial_protein_app.ui.widgets.spatial_controls import coordinate_unit_label


def cpcf_figure(result: CPCFResult, *, for_export: bool = True) -> Figure:
    """All pairs in one aligned grid; axis clipping never alters stored values."""
    pairs = result.pairs
    n = len(result.config.selected_types)
    if n < 2 or len(pairs) != n * n:
        raise ValueError("CPCF requires the complete n×n source/target result.")
    fig = Figure(figsize=(3.4 * n, .9 + 3.3 * n))
    fig.subplots_adjust(left=.65 / fig.get_figwidth(), right=1 - .25 / fig.get_figwidth(),
                        bottom=.55 / fig.get_figheight(), top=1 - .85 / fig.get_figheight(), hspace=.7, wspace=.4)
    unit = coordinate_unit_label(result.parameters["coordinate_unit"])
    available = {font.name for font in fontManager.ttflist}
    family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available), "DejaVu Sans")
    title_font = FontProperties(family=family, size=8)
    for index, pair in enumerate(pairs.itertuples()):
        ax = fig.add_subplot(n, n, index + 1)
        curve = result.curves.loc[result.curves.pair_index.eq(pair.pair_index)]
        ax.plot(curve.r, curve.g, color="#596d87", linewidth=1)
        ax.axhline(1, color="#333333", linestyle=":", linewidth=.9)
        ax.set_title(fill(str(pair.source_type), 26) + " →\n" + fill(str(pair.target_type), 26),
                     fontproperties=title_font, parse_math=False)
        ax.set_xlabel(f"r ({unit})", fontsize=9)
        ax.set_ylabel("g(r)", fontsize=9)
        ax.set_xlim(0, result.config.maximum_distance * 1.02)
        ax.set_ylim(0, 7)
        ax.set_yticks(range(8))
        ax.set_box_aspect(1)
        ax.tick_params(labelsize=8)
        if curve.g.isna().any():
            ax.text(.97, .94, "N/A: " + str(int(curve.g.isna().sum())) + " annuli", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8, color="#666666")
        if not np.isfinite(curve.g).any():
            ax.text(.5, .48, "Undefined (N/A ≠ 0)", transform=ax.transAxes, ha="center", fontsize=9)
    if for_export:
        fig.suptitle(f"CPCF — {result.parameters['sample_id']} | {n} × {n} pairs", fontsize=11,
                     y=1 - .08 / fig.get_figheight())
        fig.text(.5, .04 / fig.get_figheight(),
                 "Display y=0–7; raw values retained in CSV | g=1: homogeneous independence reference",
                 ha="center", va="bottom", fontsize=8)
    fig.__dict__["_spatial_plot_style"] = {"version": "cpcf-aligned-square-grid-v2", "pagination": False,
        "rows": n, "columns": n, "y_limits": [0, 7], "raw_values_preserved": True,
        "pair_indices": pairs.pair_index.tolist(), "all_pair_count": len(result.pairs), "line": "#596d87", "baseline": 1}
    return fig


def build_cpcf_figures(result: CPCFResult) -> dict[str, Figure]:
    return {"cpcf_pairwise": cpcf_figure(result)}
