"""Centralized CytoMAP-compatible colormaps and scalar normalization policy."""

from __future__ import annotations

from typing import Literal

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Colormap, LinearSegmentedColormap, ListedColormap, Normalize, to_hex

CytomapPlotType = Literal["continuous", "region", "interaction", "correlation"]


def get_cytomap_continuous_cmap() -> Colormap:
    """Return a named MATLAB-style jet LUT for continuous scalar spatial maps."""

    samples = colormaps["jet"](np.linspace(0.0, 1.0, 256))
    return ListedColormap(samples, name="cytomap_jet")


def get_cytomap_region_palette(n_regions: int) -> dict[str, str]:
    """Return ``jet(K+1)`` categorical Region colors with Region zero forced white."""

    if isinstance(n_regions, bool) or not isinstance(n_regions, (int, np.integer)) or n_regions < 1:
        raise ValueError("The number of actual Regions must be a positive integer.")
    if n_regions == 3:
        return {"R0": "#FFFFFF", "R1": "#00FFFF", "R2": "#FFFF00", "R3": "#FF0000"}
    jet_colors = colormaps["jet"].resampled(n_regions + 1)
    colors = {f"R{index}": to_hex(jet_colors(index)).upper() for index in range(n_regions + 1)}
    colors["R0"] = "#FFFFFF"
    return colors


def get_cytomap_region_cmap(n_regions: int) -> ListedColormap:
    """Return the categorical CytoMAP Region colormap for R0 through RK."""

    palette = get_cytomap_region_palette(n_regions)
    return ListedColormap(list(palette.values()), name="cytomap_region")


def get_cytomap_redblue_cmap() -> LinearSegmentedColormap:
    """Return the CytoMAP low-blue, near-white, high-red heatmap palette."""

    return LinearSegmentedColormap.from_list(
        "cytomap_redblue",
        [
            "#053061",
            "#2166AC",
            "#4393C3",
            "#92C5DE",
            "#D1E5F0",
            "#F7F7F7",
            "#FDDBC7",
            "#F4A582",
            "#D6604D",
            "#B2182B",
            "#67001F",
        ],
    )


def get_cytomap_colormap(plot_type: CytomapPlotType, *, n_regions: int | None = None) -> Colormap:
    """Resolve the centralized default colormap for a CytoMAP-comparable plot type."""

    if plot_type == "continuous":
        return get_cytomap_continuous_cmap()
    if plot_type == "region":
        if n_regions is None:
            raise ValueError("Region colormap requires n_regions.")
        return get_cytomap_region_cmap(n_regions)
    if plot_type in {"interaction", "correlation"}:
        return get_cytomap_redblue_cmap()
    raise ValueError(f"Unsupported CytoMAP plot type: {plot_type}")


def get_cytomap_norm(
    values: np.ndarray,
    *,
    zero_based: bool = False,
    symmetric: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Normalize:
    """Build a finite min/max normalization without implicit percentile clipping."""

    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite) and (vmin is None or vmax is None):
        raise ValueError("No finite values are available for CytoMAP color normalization.")
    lower = float(finite.min()) if vmin is None else float(vmin)
    upper = float(finite.max()) if vmax is None else float(vmax)
    if zero_based and vmin is None:
        lower = 0.0
    if symmetric:
        bound = max(abs(lower), abs(upper))
        lower, upper = -bound, bound
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("Color limits must be finite and vmin must not exceed vmax.")
    if np.isclose(lower, upper):
        if zero_based and lower == 0.0:
            upper = 1.0
        else:
            padding = max(abs(lower) * 0.01, 1e-12)
            lower, upper = lower - padding, upper + padding
    return Normalize(vmin=lower, vmax=upper)
