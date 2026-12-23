"""Signed Spearman heatmap, separate from cell enrichment centered at one."""

import numpy as np
from matplotlib import colormaps
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.path import Path
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.protein_coenrichment_results import MultiProteinSpatialScoreResult, ProteinNeighborhoodCoenrichmentResult
from spatial_protein_app.visualization.polygon_paths import polygon_path


def build_multi_protein_spatial_map(result: MultiProteinSpatialScoreResult, *, clip_geometry: BaseGeometry | None = None) -> Figure:
    """Tile existing sampled scores at the real grid spacing, without interpolation.

    Missing/non-finite centers remain empty. Optional frozen ROI geometry clips
    the display cells, including sub-grid holes; it never changes score values.
    """
    table = result.score_table
    groups = list(table.groupby("Sample", sort=False)) if "Sample" in table else [("", table)]
    figure = Figure(figsize=(8 * len(groups), 6), constrained_layout=True)
    metadata = result.parameters.get("spatial_metadata", {})
    down = isinstance(metadata, dict) and str(metadata.get("y_axis_direction", "")).casefold() == "down"
    for i, (sample, rows) in enumerate(groups):
        axes = figure.add_subplot(1, len(groups), i + 1)
        finite = rows.loc[np.isfinite(rows["Co-enrichment score"].to_numpy(dtype=float))]
        spacing = float(result.parameters["grid_spacing_um"])
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("Spatial map requires a finite positive frozen grid spacing.")
        centers = finite[["Center_X_um", "Center_Y_um"]].to_numpy(dtype=float)
        offsets = np.asarray([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * spacing
        vertices = centers[:, None, :] + offsets[None, :, :]
        artist = PolyCollection(vertices, array=finite["Co-enrichment score"].to_numpy(dtype=float),
            cmap="viridis", norm=Normalize(0, 1), edgecolors="none", linewidths=0, antialiaseds=False, snap=True)
        axes.add_collection(artist)
        if clip_geometry is not None:
            parts = list(clip_geometry.geoms) if clip_geometry.geom_type == "MultiPolygon" else [clip_geometry]
            clip = Path.make_compound_path(*(polygon_path(part) for part in parts if not part.is_empty))
            artist.set_clip_path(clip, axes.transData)
        axes.autoscale_view()
        axes.set_title("Multi-Protein Neighborhood Co-enrichment Spatial Map" + ("\n" + str(sample) if len(groups) > 1 else ""))
        axes.set_xlabel("X (µm)")
        axes.set_ylabel("Y (µm)")
        axes.set_aspect("equal", adjustable="box")
        if down:
            axes.invert_yaxis()
        figure.colorbar(artist, ax=axes, label="Co-enrichment score", panchor=False)
    return figure


def build_protein_coenrichment_heatmap(result: ProteinNeighborhoodCoenrichmentResult) -> Figure:
    """Render every protein with fixed [-1, 1] limits and honest undefined values."""
    matrix = result.correlation_matrix
    values = matrix.to_numpy(dtype=float)
    count = len(matrix)
    figure = Figure(figsize=(max(7, count * .65), max(6, count * .65)), constrained_layout=True)
    axes = figure.add_subplot(111)
    cmap = colormaps["RdBu_r"].with_extremes(bad="#dddddd")
    artist = axes.imshow(np.ma.masked_invalid(matrix.to_numpy(dtype=float)), cmap=cmap, norm=Normalize(-1, 1))
    labels = [str(c).removeprefix("CellMean_") for c in matrix.columns]
    axes.set_xticks(range(count), labels, rotation=45, ha="right")
    axes.set_yticks(range(count), labels)
    axes.set_xlabel("Protein")
    axes.set_ylabel("Protein")
    region = str(result.parameters["analysis_region_role"])
    axes.set_title(f"Protein–Protein Neighborhood Co-enrichment in {region.upper() if region == 'ecm' else 'Stroma'} ROI")
    for i in range(count):
        for j in range(count):
            value = float(values[i, j])
            axes.text(j, i, f"{value:.2f}" if np.isfinite(value) else "N/A", ha="center", va="center",
                      color="white" if np.isfinite(value) and abs(value) > .55 else "black",
                      fontsize=max(5, min(10, 90 / max(count, 1))))
    figure.colorbar(artist, ax=axes, label="Spearman ρ")
    return figure
