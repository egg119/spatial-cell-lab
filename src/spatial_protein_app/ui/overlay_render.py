"""Compose independent copies of completed spatial figures, never recompute them."""
from __future__ import annotations

import json
from copy import deepcopy
from textwrap import fill

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import EllipseCollection, PathCollection
from matplotlib.font_manager import fontManager
from matplotlib.text import Text

from spatial_protein_app.models.export_artifact import ExportArtifact, ExportCategory
from spatial_protein_app.ui.figure_viewer import clone_figure
from spatial_protein_app.ui.overlay_image import composite_image


def _apply_opacity(item, alpha):
    """Multiply captured opacity; never turn transparent faces/holes opaque."""
    if hasattr(item, "get_facecolors") and item.get_array() is None:
        faces, edges = item.get_facecolors().copy(), item.get_edgecolors().copy()
        item.set_alpha(None)
        if len(faces):
            faces[:, 3] *= alpha
            item.set_facecolors(faces)
        if len(edges):
            edges[:, 3] *= alpha
            item.set_edgecolors(edges)
    elif hasattr(item, "get_facecolor") and not hasattr(item, "get_array"):
        face, edge = list(item.get_facecolor()), list(item.get_edgecolor())
        item.set_alpha(None)
        face[3], edge[3] = face[3] * alpha, edge[3] * alpha
        item.set_facecolor(face)
        item.set_edgecolor(edge)
    else:
        previous = item.get_alpha()
        item.set_alpha(alpha if previous is None else np.asarray(previous) * alpha)


def analysis_bounds(layer):
    result = layer.result
    for name in ("window", "window_geometry", "tissue_outline"):
        geometry = getattr(result, name, None)
        if geometry is not None and not geometry.is_empty:
            return tuple(float(v) for v in geometry.bounds)
    ax = layer.figure.axes[layer.axes_index]
    x0, y0, x1, y1 = ax.dataLim.extents
    if not np.isfinite((x0, y0, x1, y1)).all():
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
    if x1 <= x0:
        x0, x1 = x0 - .5, x1 + .5
    if y1 <= y0:
        y0, y1 = y0 - .5, y1 + .5
    return float(x0), float(y0), float(x1), float(y1)


def compose_overlay(layer, source_key, preview, config):
    figure = clone_figure(layer.figure)
    figure.set_layout_engine(None)
    ax = figure.axes[layer.axes_index]
    legend = ax.get_legend()
    if legend is None:
        # Some accepted maps put their type legend in a separate, axis-off
        # subplot. Preserve it before dropping other spatial/type subplots.
        legend = next((other.get_legend() for other in figure.axes if not other.axison and other.get_legend() is not None), None)
    legend_spec = None
    if legend is not None:
        labels = [fill(text.get_text().replace("\n", " "), 27) for text in legend.get_texts()]
        if source_key == "ripley":
            labels = [label.replace("Every A:", "Sampled A:") for label in labels]
        labels = [label.replace("N/A (see Support)", "N/A (transparent)") for label in labels]
        legend_spec = (list(legend.legend_handles), labels, legend.get_title().get_text())
        legend.remove()
    # Retain exactly the selected spatial axes and its own colorbar. Other
    # protein/type panels are not squeezed into the new map or its Viewer.
    bars = [other for other in figure.axes if getattr(getattr(other, "_colorbar", None), "mappable", None) is not None
            and other._colorbar.mappable.axes is ax]
    for other in list(figure.axes):
        if other is not ax and other not in bars:
            figure.delaxes(other)
    for text in list(figure.texts):
        text.remove()
    ax.set_axes_locator(None)
    ax.set_position((.10, .12, .70, .78))
    for i, bar in enumerate(bars):
        bar.set_axes_locator(None)
        bar.set_position((.84 + .06 * i, .17, .025, .65))
    bounds = analysis_bounds(layer)
    x0, y0, x1, y1 = bounds
    if config["registration"] == "bbox":
        image_bounds = bounds
    else:
        scale = config["pixel_size_um"]
        origin = preview.metadata.get("crop_origin_local_um", [0, 0])
        image_bounds = (origin[0], origin[1], origin[0] + preview.width * scale, origin[1] + preview.height * scale)
    alpha = config["alpha"]
    # Local-association's old white/grey support guard is a presentation layer,
    # not data. Only the already-masked scalar score image belongs in overlay.
    if source_key == "local_pair_mixing":
        for image in list(ax.images):
            if image.get_array().ndim == 3:
                image.remove()
            else:
                image.set_interpolation("nearest")
    circle_count = None
    for item in [*ax.images, *ax.collections, *ax.patches, *ax.lines]:
        _apply_opacity(item, alpha)
        if hasattr(item, "get_cmap") and item.get_cmap() is not None:
            item.set_cmap(item.get_cmap().with_extremes(bad=(0, 0, 0, 0)))
        if isinstance(item, PathCollection):
            item.set_sizes([config["point_size"]])
        if source_key == "cell_density" and hasattr(item, "get_array") and item.get_array() is not None:
            values = np.ma.filled(item.get_array(), np.nan)
            finite = np.isfinite(values)
            maximum = float(np.max(values[finite])) if finite.any() else 0
            item.set_alpha(np.where(finite, np.clip(values / maximum, 0, 1) * alpha, 0) if maximum > 0
                           else np.zeros(values.shape))
        if source_key == "ripley" and isinstance(item, EllipseCollection) and item.get_gid() == "search_radius_circles":
            offsets = item.get_offsets()
            indices = np.linspace(0, len(offsets) - 1, min(150, len(offsets)), dtype=int)
            item.set_offsets(offsets[indices])
            item.set_facecolor("none")
            circle_count = {"eligible": len(offsets), "displayed": len(indices), "selection": "deterministic evenly-spaced indices"}
    ax.set_facecolor("none")
    rgb = composite_image(preview, config["enabled"], config["gains"])
    if config["flip_y"]:
        rgb = rgb[::-1]
    ix0, iy0, ix1, iy1 = image_bounds
    ax.imshow(rgb, origin="upper", extent=(ix0, ix1, iy1, iy0), interpolation="nearest", zorder=-100)
    if config["viewport"] == "full":
        view = image_bounds
    else:
        dx, dy = .05 * (x1 - x0), .05 * (y1 - y0)
        view = (x0 - dx, y0 - dy, x1 + dx, y1 + dy)
    ax.set_xlim(view[0], view[2])
    ax.set_ylim(view[3], view[1])  # physical Y-down; flipping the image does not move cells.
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Image overlay — {source_key}\n{layer.title}", fontsize=11, pad=10, parse_math=False)
    if legend_spec:
        handles, labels, title = legend_spec
        ax.set_position((.08, .12, .64, .78))
        ax.legend(handles, labels, title=title, loc="upper left", bbox_to_anchor=(.75, .94),
                  bbox_transform=figure.transFigure, frameon=True, facecolor="white", framealpha=.94, fontsize=8, title_fontsize=8)
        for i, bar in enumerate(bars):
            bar.set_position((.80 + .06 * i, .15, .025, .38))
    figure.set_size_inches(10.4 if legend_spec else 9, 7, forward=False)
    available = {font.name for font in fontManager.ttflist}
    family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available), None)
    if family:
        for text in figure.findobj(Text):
            if any("\u3400" <= char <= "\u9fff" for char in text.get_text()):
                text.set_fontfamily(family)
    metadata = deepcopy(config) | {"source_module": source_key, "source_layer": layer.key, "source_layer_title": layer.title,
        "source_result_type": type(layer.result).__name__, "source_parameters": deepcopy(getattr(layer.result, "parameters", {})),
        "source_results_parameters": [deepcopy(getattr(result, "parameters", {}))
                                      for result in (layer.related_results or (layer.result,))],
        "image_path": str(preview.path), "image_name": preview.path.name, "image": deepcopy(preview.metadata),
        "image_extent_xyxy_um": list(image_bounds), "analysis_bounds_xyxy_um": list(bounds), "view_bounds_xyxy_um": list(view),
        "y_direction": "down", "channels": [{"name": name, "selected": enabled, "color": color, "gain": gain}
            for name, enabled, color, gain in zip(preview.names, config["enabled"], preview.colors, config["gains"], strict=True)],
        "ripley_circle_display": circle_count, "compositing": "sum(normalized_channel * gain * RGB), clip [0,1]",
        "opacity_policy": "multiply captured artist opacity; preserve transparent faces and missing support",
        "analysis_recomputed": False, "png_dpi": 300,
        "svg_note": "analysis artists retain source vector/raster semantics; imported image is embedded raster preview"}
    return figure, metadata


def overlay_artifacts(figure, metadata):
    # Export never renders a live Qt canvas in a worker or reads draft controls.
    snapshot = clone_figure(figure)
    FigureCanvasAgg(snapshot)
    record = json.dumps(metadata, ensure_ascii=False, indent=2, default=lambda value: value.tolist()
                        if isinstance(value, np.ndarray) else str(value))
    artifacts = []
    for extension, category in (("png", ExportCategory.FIGURES), ("svg", ExportCategory.VECTOR_FIGURES)):
        def write(path, extension=extension):
            snapshot.savefig(path, format=extension, dpi=300)
        artifacts.append(ExportArtifact(f"overlay_{extension}", f"叠加映射结果图 {extension.upper()}", category,
                                       f".{extension}", "_image_overlay", write, True))
    artifacts.append(ExportArtifact("overlay_json", "叠加映射参数记录 JSON", ExportCategory.METADATA, ".json", "_image_overlay",
                                   lambda path: path.write_text(record, encoding="utf-8"), True))
    return artifacts
