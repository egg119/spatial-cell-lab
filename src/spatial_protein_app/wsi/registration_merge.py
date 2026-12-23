"""Stream registered fluorescence planes in fixed level-zero coordinates."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import ceil, cos, floor, hypot, radians, sin
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from threading import Event
from time import perf_counter
from typing import IO, Any, Literal

import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from tifffile import TiffWriter

from .converter import _publish
from .extensions import AnnotationRecord
from .mrxs_writer import colors
from .readers import Pixels, SlideCoordinateSystem, SlideReader, TiffPyramidReader
from .registration import Progress, phase_shift, physical_ratio


@dataclass(frozen=True, slots=True)
class RegisteredRoundInput:
    reader: SlideReader
    label: str
    dx_px: float = 0.0
    dy_px: float = 0.0
    angle_deg: float = 0.0
    scale: float = 1.0
    channel_indices: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class MergeExportConfig:
    scope: Literal["overlap", "roi", "fixed"] = "overlap"
    compression: Literal["zstd", "lzw", "none"] = "zstd"
    tile_size: int = 256
    interpolation_order: Literal[0, 1] = 1
    include_pyramid: bool = True
    max_output_pixels: int = 64_000_000


_DEFAULT_CONFIG = MergeExportConfig()


@dataclass(frozen=True, slots=True)
class MergeExportResult:
    output_path: Path
    width: int
    height: int
    channels: tuple[str, ...]
    dtype: str
    pixel_size_um: tuple[float, float] | None
    origin_fixed_px: tuple[int, int]
    dapi_qc: dict[str, Any] | None
    elapsed_ms: float


def _check(cancel: Event) -> None:
    if cancel.is_set():
        raise InterruptedError("配准合并导出已取消。")


@dataclass(frozen=True, slots=True)
class _Pose:
    dx: float
    dy: float
    c: float
    s: float
    rx: float
    ry: float

    def project(self, x: int, y: int) -> tuple[float, float]:
        u, v = x * self.rx, y * self.ry
        return self.c * u - self.s * v + self.dx, self.s * u + self.c * v + self.dy


def _pose(fixed: SlideReader, moving: RegisteredRoundInput, co: SlideCoordinateSystem) -> _Pose:
    rx, ry = physical_ratio(fixed, moving.reader, x_um=co.x_um, y_um=co.y_um) if co.calibrated else (1., 1.)
    rx, ry = rx * moving.scale, ry * moving.scale
    if not np.isfinite([moving.dx_px, moving.dy_px, moving.angle_deg, rx, ry]).all() or min(rx, ry) <= 0:
        raise ValueError("配准偏移和旋转须有限，缩放须为有限正数。")
    angle = radians(moving.angle_deg)
    # Eliminate tiny sin/cos errors at quarter turns before floor/ceil and edge sampling.
    c, s = cos(angle), sin(angle)
    return _Pose(moving.dx_px, moving.dy_px, 0. if abs(c) < 1e-15 else c, 0. if abs(s) < 1e-15 else s, rx, ry)


def compute_merge_bounds(
    fixed: SlideReader, rounds: Sequence[RegisteredRoundInput], config: MergeExportConfig, *,
    roi: AnnotationRecord | BaseGeometry | None = None, coordinates: SlideCoordinateSystem | None = None,
) -> tuple[int, int, int, int]:
    """Return a half-open bounding rectangle. ROI geometry is in micrometres."""
    co = coordinates or fixed.info.coordinates
    fw, fh = fixed.info.sizes[0]
    area = box(0, 0, fw, fh)
    if config.scope == "overlap":
        for moving in rounds:
            pose = _pose(fixed, moving, co)
            w, h = moving.reader.info.sizes[0]
            footprint = Polygon([pose.project(x, y) for x, y in ((0, 0), (w, 0), (w, h), (0, h))])
            area = area.intersection(footprint)
            if area.is_empty or area.area <= 0:
                raise ValueError("各轮切片没有共同重合区域。")
    elif config.scope == "roi":
        if not co.calibrated:
            raise ValueError("请先校准主切片像素尺寸再导出 ROI。")
        geometry = roi.geometry if isinstance(roi, AnnotationRecord) else roi
        if geometry is None or geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
            raise ValueError("请锁定有效的面状 ROI。")
        clipped = geometry.intersection(box(0, 0, *co.pixel_to_um(fw, fh)))
        if clipped.is_empty or clipped.area <= 0:
            raise ValueError("ROI 与主切片无交集。")
        left, top, right, bottom = clipped.bounds
        area = box(*co.um_to_pixel(left, top), *co.um_to_pixel(right, bottom))
    elif config.scope != "fixed":
        raise ValueError("未知的合并导出范围。")
    left, top, right, bottom = area.bounds
    x0, y0, x1, y1 = max(0, floor(left)), max(0, floor(top)), min(fw, ceil(right)), min(fh, ceil(bottom))
    if type(config.max_output_pixels) is not int or config.max_output_pixels <= 0:
        raise ValueError("导出像素预算须为正整数。")
    if (x1 - x0) * (y1 - y0) > config.max_output_pixels:
        raise ValueError(f"导出范围超过 {config.max_output_pixels} 像素，请先锁定较小的 ROI。")
    return x0, y0, x1, y1


@dataclass(frozen=True, slots=True)
class _Plane:
    reader: SlideReader
    index: int
    pose: _Pose | None
    name: str
    color: int

    def read(self, x: int, y: int, w: int, h: int) -> Pixels:
        read_plane = getattr(self.reader, "read_plane", None)
        if read_plane is not None:
            return np.asarray(read_plane(0, x, y, w, h, self.index))
        return np.asarray(self.reader.read_region(0, x, y, w, h)[..., self.index])

    def sample(self, x: int, y: int, w: int, h: int, order: int, cancel: Event) -> Pixels:
        _check(cancel)
        p = self.pose
        if p is None:
            return self.read(x, y, w, h)
        sw, sh = self.reader.info.sizes[0]
        px = np.arange(x, x + w) - p.dx
        py = np.arange(y, y + h)[:, None] - p.dy
        mx = (p.c * px + p.s * py) / p.rx
        my = (-p.s * px + p.c * py) / p.ry
        left, top = max(0, floor(mx.min()) - 2), max(0, floor(my.min()) - 2)
        right, bottom = min(sw, ceil(mx.max()) + 3), min(sh, ceil(my.max()) + 3)
        if right <= left or bottom <= top:
            return np.zeros((h, w), dtype=self.reader.info.dtype)
        # A tiny scale can map a single tile to a whole scanner image. Split
        # the destination until each source read (including halo) stays bounded.
        if max(right - left, bottom - top) > 512:
            if w >= h:
                a = self.sample(x, y, w // 2, h, order, cancel)
                b = self.sample(x + w // 2, y, w - w // 2, h, order, cancel)
                return np.hstack((a, b))
            a = self.sample(x, y, w, h // 2, order, cancel)
            b = self.sample(x, y + h // 2, w, h - h // 2, order, cancel)
            return np.vstack((a, b))
        source = self.read(left, top, right - left, bottom - top)
        values = ndimage.map_coordinates(source, (my - top, mx - left), output=np.float64,
                                         order=order, mode="constant", cval=0, prefilter=False)
        return np.asarray(np.clip(np.rint(values), 0, np.iinfo(source.dtype).max), dtype=source.dtype)


def _planes(
    fixed: SlideReader, rounds: Sequence[RegisteredRoundInput], co: SlideCoordinateSystem,
) -> tuple[list[_Plane], list[int]]:
    planes: list[_Plane] = []
    used: set[str] = set()
    dapi: list[int] = []
    for number, item in enumerate((RegisteredRoundInput(fixed, "R1"), *rounds), 1):
        info = item.reader.info
        if info.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
            raise ValueError("合并仅支持无符号 8/16 位通道。")
        pose = _pose(fixed, item, co) if number > 1 else None
        label = item.label.strip() or f"R{number}"
        selected = item.channel_indices if item.channel_indices is not None else tuple(range(len(info.channels)))
        if (not selected or len(set(selected)) != len(selected)
                or any(type(i) is not int or not 0 <= i < len(info.channels) for i in selected)):
            raise ValueError(f"{label} 通道选择为空、重复或越界。")
        palette = colors(item.reader)
        for i in selected:
            base = f"{label}_{info.channels[i]}"
            name, suffix = base, 2
            while name.casefold() in used:
                name = f"{base}_{suffix}"
                suffix += 1
            used.add(name.casefold())
            rgba = int.from_bytes(bytes.fromhex(palette[i][1:] + "ff"), "big", signed=True)
            if "dapi" in info.channels[i].casefold() and len(dapi) == (0 if number == 1 else 1):
                dapi.append(len(planes))
            planes.append(_Plane(item.reader, i, pose, name, rgba))
    if len(planes) > 32:
        raise ValueError("合并通道超过读取器支持的 32 个，请减少纳入通道。")
    return planes, dapi


class _NoTexture(ValueError):
    """An export remains valid even when no DAPI patch is measurable."""


def _qc_inset(a: Pixels, b: Pixels, guard: int) -> int | None:
    """Keep the measured rectangle inside both convex source footprints.

    A nonzero sample beyond each corner witnesses support there. A rotated
    zero wedge may extend past the guard, so contract until all four corner
    squares contain signal in each plane. Never mask zeros inside the patch.
    """
    limit = (min(a.shape) - 8) // 2  # phase_shift needs at least 8 x 8
    inset = guard
    for plane in (a, b):
        for corner in (plane, plane[::-1], plane[:, ::-1], plane[::-1, ::-1]):
            if corner[:inset + 1, :inset + 1].any():
                continue
            rows, cols = np.nonzero(corner[:limit + 1, :limit + 1])
            if not len(rows):
                return None
            inset = int(np.maximum(rows, cols).min())
    return inset


def measure_dapi_alignment(
    merged_path: Path, r1_dapi_index: int, r2_dapi_index: int, *, cancel: Event | None = None,
) -> dict[str, Any]:
    """Measure one textured L0 window. Displacements apply to the second DAPI.

    Prefer full supported windows on a 3 x 3 grid, then joint contrast,
    independently of correlation or estimated shift. Coordinates are local
    to the exported image.
    """
    stop = cancel or Event()
    _check(stop)
    with TiffPyramidReader(merged_path) as image:
        indices = (r1_dapi_index, r2_dapi_index)
        if len(set(indices)) != 2 or min(indices) < 0 or max(indices) >= len(image.info.channels):
            raise ValueError("请选择两个不同且有效的 DAPI 通道。")
        width, height = image.info.sizes[0]
        if min(width, height) < 8:
            raise _NoTexture("导出区域太小，无法测量 DAPI 配准。")
        # Exclude the outward-rounded fractional edge and interpolation halo.
        guard = min(2, (min(width, height) - 8) // 2)
        w, h = min(256 + 2 * guard, width), min(256 + 2 * guard, height)
        co = image.info.coordinates
        best: tuple[tuple[int, float], int, int, Pixels, Pixels] | None = None
        for y in sorted({0, (height - h) // 2, height - h}):
            for x in sorted({0, (width - w) // 2, width - w}):
                _check(stop)
                a, b = (image.read_plane(0, x, y, w, h, i).astype(np.float32) for i in indices)
                inset = _qc_inset(a, b, guard)
                if inset is None:
                    continue
                a = a[inset:h - inset, inset:w - inset]
                b = b[inset:h - inset, inset:w - inset]
                contrast = float(a.std()) * float(b.std())
                score = (a.size, contrast)
                if contrast > 0 and (best is None or score > best[0]):
                    best = score, x + inset, y + inset, a, b
    if best is None:
        raise _NoTexture("没有可测量的双轮 DAPI 纹理。")
    _check(stop)
    _, x, y, a, b = best
    h, w = a.shape
    try:
        dx, dy = phase_shift(a, b, taper=True)
    except ValueError as error:
        raise _NoTexture(str(error)) from error
    return {
        "window_px": (x, y, w, h),
        "channel_indices": indices,
        "pearson": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
        "dx_px": dx, "dy_px": dy, "residual_px": hypot(dx, dy),
        "residual_um": co.distance_um(dx, dy) if co.calibrated else None,
    }


def _reduce(tile: Pixels, w: int, h: int) -> Pixels:
    """Mean of 2x2 blocks with replicated odd edges and no uint16 overflow."""
    if w % 2:
        tile[:h, w] = tile[:h, w - 1]
    if h % 2:
        tile[h] = tile[h - 1]
    total = np.add(tile[::2, ::2], tile[1::2, ::2], dtype=np.uint32)
    total += tile[::2, 1::2]
    total += tile[1::2, 1::2]
    return np.asarray((total + 2) // 4, dtype=tile.dtype)


def _assemble(
    spool: IO[bytes], offset: int, tile: Pixels, channel: int, col: int, row: int, cols: int, rows: int,
) -> None:
    """Join up to four half-size tiles of the preceding level in CYX order."""
    half = tile.shape[0] // 2
    nbytes = half * half * tile.dtype.itemsize
    for j in range(min(2, rows - 2 * row)):
        for i in range(min(2, cols - 2 * col)):
            index = (channel * rows + 2 * row + j) * cols + 2 * col + i
            spool.seek(offset + index * nbytes)
            block = np.frombuffer(spool.read(nbytes), dtype=tile.dtype)
            tile[j * half:(j + 1) * half, i * half:(i + 1) * half] = block.reshape(half, half)


def _write_pyramid(
    path: Path, planes: list[_Plane], config: MergeExportConfig, bounds: tuple[int, int, int, int],
    dtype: np.dtype[Any], co: SlideCoordinateSystem, cancel: Event, report: Progress,
) -> None:
    x0, y0, x1, y1 = bounds
    sizes = [(x1 - x0, y1 - y0)]
    while config.include_pyramid and max(sizes[-1]) > 512:
        width, height = sizes[-1]
        sizes.append(((width + 1) // 2, (height + 1) // 2))
    side = config.tile_size
    total = sum(ceil(w / side) * ceil(h / side) for w, h in sizes) * len(planes)
    metadata: dict[str, Any] = {
        "axes": "CYX",
        "Channel": {"Name": [p.name for p in planes], "Color": [p.color for p in planes]},
    }
    if co.calibrated:
        metadata.update(PhysicalSizeX=co.x_um, PhysicalSizeY=co.y_um, PhysicalSizeXUnit="µm", PhysicalSizeYUnit="µm")

    # SubIFDs are written level by level. Only pre-reduced tiles need disk
    # staging. Full-resolution pixels pass directly from the sampler to TIFF.
    completed = 0
    with TemporaryFile(dir=path.parent) as spool, TiffWriter(path, bigtiff=True, ome=True) as writer:
        def tiles(level: int, start: int) -> Iterator[Pixels]:
            nonlocal completed
            width, height = sizes[level]
            prev_w, prev_h = sizes[max(0, level - 1)]
            for channel, plane in enumerate(planes):
                for y in range(0, height, side):
                    for x in range(0, width, side):
                        _check(cancel)
                        w, h = min(side, width - x), min(side, height - y)
                        tile = np.zeros((side, side), dtype=dtype)
                        if level == 0:
                            tile[:h, :w] = plane.sample(x0 + x, y0 + y, w, h, config.interpolation_order, cancel)
                        else:
                            _assemble(spool, start, tile, channel, x // side, y // side, ceil(prev_w / side), ceil(prev_h / side))
                        if level + 1 < len(sizes):
                            spool.seek(0, 2)
                            spool.write(_reduce(tile, w, h).tobytes())
                        completed += 1
                        if completed == 1 or completed % max(1, total // 100) == 0:
                            report(95 * completed // total, f"合并写入第 {level + 1}/{len(sizes)} 层 · {plane.name}")
                        _check(cancel)
                        yield tile

        start = 0
        for level, (width, height) in enumerate(sizes):
            next_start = spool.seek(0, 2)
            writer.write(
                tiles(level, start), shape=(len(planes), height, width), dtype=dtype,
                tile=(side, side), compression=None if config.compression == "none" else config.compression,
                photometric="minisblack", maxworkers=1, metadata=metadata if level == 0 else None,
                subifds=len(sizes) - 1 if level == 0 else None, subfiletype=1 if level else 0,
            )
            start = next_start


def export_merged_ome_tiff(
    fixed: SlideReader, rounds: Sequence[RegisteredRoundInput], output_path: Path,
    config: MergeExportConfig = _DEFAULT_CONFIG, *,
    roi: AnnotationRecord | BaseGeometry | None = None, coordinates: SlideCoordinateSystem | None = None,
    cancel: Event | None = None, progress: Progress | None = None,
) -> MergeExportResult:
    """Export all fixed channels followed by the selected moving planes.

    Input readers remain caller-owned. A calibrated override applies to both
    registration and OME metadata. QC is optional for missing or blank DAPI.
    """
    started = perf_counter()
    stop = cancel or Event()
    report = progress or (lambda _value, _text: None)
    _check(stop)
    if not rounds:
        raise ValueError("请至少选择一轮已配准的切片。")
    if config.compression not in ("zstd", "lzw", "none") or config.interpolation_order not in (0, 1):
        raise ValueError("不支持的压缩或插值方式。")
    if type(config.tile_size) is not int or not 16 <= config.tile_size <= 512 or config.tile_size % 16:
        raise ValueError("瓦片边长须为 16 至 512 内的 16 倍数。")
    if output_path.exists():
        raise FileExistsError("目标文件已存在，不会覆盖原图或已有导出。")
    co = coordinates or fixed.info.coordinates
    bounds = compute_merge_bounds(fixed, rounds, config, roi=roi, coordinates=co)
    x0, y0, x1, y1 = bounds
    planes, dapi = _planes(fixed, rounds, co)
    dtype = np.dtype("uint16" if any(p.reader.info.dtype.itemsize == 2 for p in planes) else "uint8")
    report(0, "准备合并已配准的各轮通道")
    with NamedTemporaryFile(dir=output_path.parent, suffix=".part", delete=False) as file:
        temp = Path(file.name)
    try:
        _write_pyramid(temp, planes, config, bounds, dtype, co, stop, report)
        _check(stop)
        qc = None
        if len(dapi) >= 2:
            report(96, "回读合并图并测量双轮 DAPI 对齐")
            try:
                qc = measure_dapi_alignment(temp, dapi[0], dapi[1], cancel=stop)
            except _NoTexture:
                report(98, "共同 DAPI 纹理不足，无法量化对齐残差")
        _check(stop)
        _publish(temp, output_path)
    finally:
        temp.unlink(missing_ok=True)
    report(100, "配准合并导出完成")
    return MergeExportResult(
        output_path, x1 - x0, y1 - y0, tuple(p.name for p in planes), dtype.name,
        (co.x_um, co.y_um) if co.calibrated else None, (x0, y0), qc, (perf_counter() - started) * 1000,
    )
