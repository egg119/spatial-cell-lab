"""Bounded, level-aware exports; raw statistics never see the display LUT."""

from __future__ import annotations

import csv
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from typing import Any

import imagecodecs
import numpy as np
from PIL import Image, ImageDraw
from shapely import box, get_parts, intersects_xy, prepare

from spatial_protein_app.models.dataset import SpatialDataset

from .extensions import AnnotationRecord, CellSegmentationLayerData
from .project_io import csv_literal
from .readers import TILE, Pixels, SlideCoordinateSystem, SlideReader
from .tiles import ChannelDisplay, compose, fluorescence_tile, initial_display, subtract_fluorescence


@dataclass(frozen=True)
class FovOptions:
    channels: bool = True
    composite: bool = True
    overlay: bool = True
    statistics: bool = True
    pseudocolor: bool = False
    scale_bar: bool = False
    format: str = "png"
    max_pixels: int = 16_000_000


DEFAULT_OPTIONS = FovOptions()


def _safe(text: str) -> str:
    return "".join(c if c.isalnum() or c in " -_" else "_" for c in text)[:60].strip() or "ROI"


def _check(cancel: Event) -> None:
    if cancel.is_set():
        raise InterruptedError("已取消视野导出。")


def _save(path: Path, data: Pixels, scale: float) -> None:
    if scale and min(data.shape[:2]) >= 64:
        length = data.shape[1] * 0.25 * scale
        unit = 10 ** math.floor(math.log10(length))
        um = max((v * unit for v in (1, 2, 5) if v * unit <= length), default=unit)
        x, y = data.shape[1] - 10, data.shape[0] - 10
        mask = Image.new("L", (data.shape[1], data.shape[0]))
        draw = ImageDraw.Draw(mask)
        left = x - round(um / scale)
        draw.line((left, y, x, y), fill=255, width=3)
        draw.text((x, y - 6), f"{um:g} µm", anchor="rb", fill=255)
        data = data.copy()
        data[max(0, y - 25) : y + 5, max(0, min(left, x - 75) - 4) : x + 4] = 0
        data[np.asarray(mask) > 0] = np.iinfo(data.dtype).max
    if path.suffix == ".tiff":
        import tifffile

        tifffile.imwrite(path, data, photometric="rgb" if data.ndim == 3 else "minisblack")
    elif data.dtype == np.uint16 and data.ndim == 3:
        path.write_bytes(imagecodecs.png_encode(data))
    else:
        Image.fromarray(data).save(path)


def _stats(plane: Pixels, valid: Pixels) -> dict[str, float]:
    # Exact linear percentiles from integer counts, including true zeroes.
    counts = np.zeros(1 << (8 * plane.itemsize), dtype=np.int64)
    for i in range(0, len(plane), 128):
        counts += np.bincount(plane[i : i + 128][valid[i : i + 128]], minlength=len(counts))
    cdf = counts.cumsum()
    if not cdf[-1]:
        return {}

    def quantile(q: float) -> float:
        pos = q * (cdf[-1] - 1)
        low, high = np.searchsorted(cdf, [math.floor(pos), math.ceil(pos)], side="right")
        return float(low + (high - low) * (pos - math.floor(pos)))

    x = np.arange(len(counts), dtype=float)
    mean = float(np.average(x, weights=counts))
    return dict(mean=mean, median=quantile(0.5), p95=quantile(0.95), std=math.sqrt(float(np.average((x - mean) ** 2, weights=counts))))


def _outline(
    image: Pixels, roi: Any, layer: CellSegmentationLayerData | None, x: int, y: int, mx: float, my: float, cancel: Event
) -> Pixels:
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)

    def trace(shape: Any, color: str) -> None:
        for part in get_parts(shape):
            if part.geom_type != "Polygon":
                continue
            for ring in (part.exterior, *part.interiors):
                draw.line(
                    [(min(canvas.width - 1, max(0, px / mx - x)), min(canvas.height - 1, max(0, py / my - y))) for px, py in ring.coords],
                    fill=color,
                    width=2,
                )

    if layer:
        for outlines, color in ((layer.cell_polygons_um, "#00FFFF"), (layer.nucleus_polygons_um, "#FF44EE")):
            if outlines is not None:
                for i, poly in enumerate(outlines):
                    if i % 256 == 0:
                        _check(cancel)
                    if poly is not None and roi.intersects(poly):
                        trace(poly.intersection(roi), color)
    trace(roi, "#FFFF00")
    return np.asarray(canvas)


def _cells(folder: Path, roi: Any, area: float, dataset: SpatialDataset, cancel: Event) -> dict[str, Any]:
    frame = dataset.frame
    selected = frame.loc[intersects_xy(roi, frame[dataset.x_column].to_numpy(float), frame[dataset.y_column].to_numpy(float))]
    with (folder / "cells.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(map(csv_literal, selected.columns))
        for i, row in enumerate(selected.itertuples(index=False, name=None)):
            if i % 500 == 0:
                _check(cancel)
            writer.writerow(map(csv_literal, row))
    result: dict[str, Any] = dict(cell_count=len(selected), cells_per_mm2=len(selected) / area if area else "")
    if len(selected):
        for col in selected.columns:
            if str(col).startswith("CellMean_"):
                result[str(col)] = selected[col].mean()
    return result


def _region(
    reader: SlideReader,
    folder: Path,
    record: AnnotationRecord,
    cancel: Event,
    progress: Callable[[float], None],
    opt: FovOptions,
    co: SlideCoordinateSystem,
    controls: tuple[ChannelDisplay, ...],
    gray: int | None,
    strength: int,
    dataset: SpatialDataset | None,
    layer: CellSegmentationLayerData | None,
) -> dict[str, Any]:
    info = reader.info
    roi = record.geometry.intersection(box(0, 0, *co.pixel_to_um(*info.sizes[0])))
    if not roi.area:
        raise ValueError(f"{record.name} 不在切片内或不是面区域。")
    prepare(roi)
    a, b, c, d = roi.bounds

    def bounds(mx: float, my: float, w: int, h: int) -> tuple[int, int, int, int]:
        return math.floor(a / mx), math.floor(b / my), min(w, math.ceil(c / mx)), min(h, math.ceil(d / my))

    x0, y0, x1, y1 = bounds(co.x_um, co.y_um, *info.sizes[0])
    names = info.channels[:3] if info.composite else info.channels
    n = len(names)
    # Account for raw planes, optional filtered planes, RGB, mask, encoder and overlay.
    filtered = bool(strength and not info.composite)
    budget = min(opt.max_pixels, 16_000_000, 256 * 1024**2 // (n * info.dtype.itemsize * (1 + filtered) + 16))
    for level, (sx, sy) in enumerate(info.scales):
        mx, my = co.x_um * sx, co.y_um * sy
        x, y, right, bottom = bounds(mx, my, *info.sizes[level])
        w, h = right - x, bottom - y
        if w > 0 and h > 0 and w * h <= budget:
            break
    else:
        raise ValueError(f"{record.name} 超出像素预算，请先转换为金字塔切片或缩小范围。")
    area = roi.area / 1e6 if co.calibrated else 0.0
    row: dict[str, Any] = dict(
        name=record.name,
        id=record.annotation_id,
        type=record.annotation_kind or record.role,
        role=record.role,
        level=level,
        x=x0,
        y=y0,
        w=x1 - x0,
        h=y1 - y0,
        output_width=w,
        output_height=h,
        um_per_px_x=mx if co.calibrated else "",
        um_per_px_y=my if co.calibrated else "",
        area_mm2=area or "",
        cell_count="",
        cells_per_mm2="",
    )
    raw = np.zeros((h, w, n), info.dtype) if opt.channels or opt.statistics else None
    mask = np.zeros((h, w), bool)
    display = np.zeros((h, w, 3), np.uint8) if opt.composite or opt.overlay else None
    signal = np.zeros_like(raw) if raw is not None and filtered and opt.channels and opt.pseudocolor else raw
    invert = getattr(reader, "miniswhite", False)
    cols = range(x // TILE, math.ceil(right / TILE))
    rows = range(y // TILE, math.ceil(bottom / TILE))
    total = len(cols) * len(rows)
    done = 0
    for j in rows:
        for i in cols:
            _check(cancel)
            if filtered:
                block, bg = fluorescence_tile(reader, level, i, j)
                shown = subtract_fluorescence(block, bg, strength)
            else:
                block = shown = reader.read_tile(level, i, j)
            left, top = i * TILE, j * TILE
            u, v = max(x, left), max(y, top)
            r, s = min(right, left + TILE), min(bottom, top + TILE)
            src = np.s_[v - top : s - top, u - left : r - left]
            dst = np.s_[v - y : s - y, u - x : r - x]
            valid = intersects_xy(roi, (np.arange(u, r) + 0.5) * mx, ((np.arange(v, s) + 0.5) * my)[:, None])
            if info.composite and block.shape[-1] == 4:
                valid &= block[src][:, :, 3] > 0
            mask[dst] = valid
            if raw is not None:
                raw[dst] = block[src][:, :, :n]
            if signal is not None and signal is not raw:
                signal[dst] = shown[src]
            if display is not None:
                display[dst] = compose(shown[src], info, controls, invert, gray)[:, :, :3]
            done += 1
            if done % max(1, total // 100) == 0:
                progress(0.68 * done / total)
    row["valid_pixels"] = int(mask.sum())
    if not row["valid_pixels"]:
        raise ValueError(f"{record.name} 在第 {level} 层没有有效像素。")
    if raw is not None:
        raw[~mask] = 0
    if display is not None:
        display[~mask] = 0
    scale = mx if opt.scale_bar and co.calibrated else 0.0
    ext = "." + opt.format
    if raw is not None and opt.channels and info.composite:
        _save(folder / ("RGB" + ext), raw, scale)
    for k, name in enumerate(names):
        _check(cancel)
        if raw is None:
            break
        plane = raw[:, :, k]
        if opt.statistics:
            prefix = name if names.count(name) == 1 else f"ch{k + 1:02}_{name}"
            row.update({f"{prefix}_{key}": val for key, val in _stats(plane, mask).items()})
        if opt.channels and not info.composite:
            if opt.pseudocolor:
                assert signal is not None
                plane = np.zeros((h, w, 3), np.uint8)
                solo = tuple(replace(ctrl, enabled=k == idx) for idx, ctrl in enumerate(controls))
                for start in range(0, h, 128):
                    _check(cancel)
                    band = slice(start, start + 128)
                    plane[band] = compose(signal[band], info, solo, invert)
                plane[~mask] = 0
            _save(folder / (f"ch{k + 1:02}_{_safe(name)}" + ext), plane, scale)
        progress(0.68 + 0.25 * (k + 1) / n)
    _check(cancel)
    if display is not None and opt.composite:
        _save(folder / ("composite" + ext), display, scale)
    if display is not None and opt.overlay:
        _save(folder / ("overlay" + ext), _outline(display, roi, layer, x, y, mx, my, cancel), scale)
    if opt.statistics and dataset is not None:
        row.update(_cells(folder, roi, area, dataset, cancel))
    return row


def export_fovs(
    reader: SlideReader,
    destination: Path,
    regions: Sequence[AnnotationRecord],
    cancel: Event,
    progress: Callable[[int, str], None],
    *,
    options: FovOptions = DEFAULT_OPTIONS,
    coordinates: SlideCoordinateSystem | None = None,
    controls: tuple[ChannelDisplay, ...] = (),
    gray_channel: int | None = None,
    background_strength: int = 0,
    datasets: Mapping[str, SpatialDataset] | None = None,
    linked_dataset: SpatialDataset | None = None,
    layer: CellSegmentationLayerData | None = None,
) -> Path:
    """Export to a new directory. Pixel statistics include zeros inside valid ROI support."""
    if destination.exists():
        raise FileExistsError("导出目录已存在，不会覆盖。")
    if (
        not regions
        or not any((options.channels, options.composite, options.overlay, options.statistics))
        or options.format not in ("png", "tiff")
    ):
        raise ValueError("请选择面状区域、输出内容及 PNG/TIFF 格式。")
    co = coordinates or reader.info.coordinates
    lut = controls or initial_display(reader)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".fov-") as stage:
        root = Path(stage) / "export"
        root.mkdir()
        summary = []
        for index, record in enumerate(regions):
            _check(cancel)
            folder = root / f"{index + 1:03}_{_safe(record.name)}"
            folder.mkdir()

            def notify(fraction: float, i: int = index, name: str = record.name) -> None:
                progress(int((i + fraction) * 99 / len(regions)), f"视野 {i + 1}/{len(regions)} · {name}")

            summary.append(
                _region(
                    reader,
                    folder,
                    record,
                    cancel,
                    notify,
                    options,
                    co,
                    lut,
                    gray_channel,
                    background_strength,
                    (datasets or {}).get(record.annotation_id, linked_dataset),
                    layer,
                )
            )
        if options.statistics:
            fields = list(dict.fromkeys(key for row in summary for key in row))
            with (root / "fov_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(map(csv_literal, fields))
                for row in summary:
                    writer.writerow(csv_literal(row.get(key, "")) for key in fields)
        _check(cancel)
        if destination.exists():
            raise FileExistsError("导出目录已存在。")
        root.rename(destination)
    progress(100, "视野导出完成")
    return destination
