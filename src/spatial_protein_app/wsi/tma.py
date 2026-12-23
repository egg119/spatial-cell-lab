"""Bounded TMA detection, physical grid editing and per-core interchange."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from typing import Any
from uuid import uuid4

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from shapely.geometry import Point

from .extensions import AnnotationRecord, PointMarkerRecord, TMAGridSpec
from .project_io import csv_literal
from .readers import MAX_DECODE_BYTES, SlideCoordinateSystem, SlideReader

DIAMETERS = (0.6, 1.0, 1.5, 2.0)
VALID = "#00E5A0"
MISS = "#FF6B6B"
XY = tuple[float, float]
Array = np.ndarray[Any, Any]


@dataclass(frozen=True, slots=True)
class TMACore:
    row: int
    col: int
    core_id: str
    center_um: XY
    diameter_um: float
    missing: bool = False
    tissue_fraction: float = 0.0
    sample_label: str = ""

    def annotation(self, slide_id: str) -> AnnotationRecord:
        note = f"{'Miss' if self.missing else 'Valid'} · 组织占比 {self.tissue_fraction:.2%}"
        if self.sample_label:
            note += f" · 样本：{self.sample_label}"
        return AnnotationRecord(
            uuid4().hex, self.core_id, "TMA", Point(self.center_um).buffer(self.diameter_um / 2, quad_segs=48),
            MISS if self.missing else VALID, note=note, source_slide_id=slide_id, drawn=True, annotation_kind="tma_core",
        )


@dataclass(frozen=True, slots=True)
class _Tissue:
    mask: Array
    pixel_um: XY

    def fraction(self, center: XY, diameter: float) -> float:
        sx, sy = self.pixel_um
        cx, cy = center
        radius = diameter / 2
        h, w = self.mask.shape
        left, right = max(0, int((cx-radius)/sx)), min(w, math.ceil((cx+radius)/sx))
        top, bottom = max(0, int((cy-radius)/sy)), min(h, math.ceil((cy+radius)/sy))
        if right <= left or bottom <= top:
            return 0.0
        y, x = np.ogrid[top:bottom, left:right]
        disk = ((x+.5)*sx-cx)**2 + ((y+.5)*sy-cy)**2 <= radius**2
        area = int(np.count_nonzero(disk))
        if left == 0 or right == w or top == 0 or bottom == h:
            area = max(area, round(math.pi*radius**2/(sx*sy)))
        return float(np.count_nonzero(self.mask[top:bottom, left:right] & disk) / max(1, area))


@dataclass(frozen=True, slots=True)
class TMAGridPlan:
    rows: int
    cols: int
    origin_um: XY
    pitch_x_um: float
    pitch_y_um: float
    diameter_mm: float
    rotation_deg: float = 0.0
    flip_rows: bool = False
    flip_columns: bool = False
    orientation: str = "TL"
    threshold: float | None = None
    cores: tuple[TMACore, ...] = ()
    _tissue: _Tissue | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (self.orientation not in ("TL", "TR", "BL", "BR") or not 1 <= self.rows <= 100 or not 1 <= self.cols <= 100
                or not 0 < self.diameter_mm <= 10 or not 0 < self.pitch_x_um or not 0 < self.pitch_y_um):
            raise ValueError("请检查 TMA 起点、行列数、芯径和间距。")

    def spec(self, numbering: bool = False) -> TMAGridSpec:
        # The legacy spec accepts only nominal diameters. Its geometry uses explicit pitches.
        nominal = min(DIAMETERS, key=lambda d: abs(d-self.diameter_mm))
        return TMAGridSpec(
            self.rows, self.cols, self.origin_um, nominal, self.rotation_deg,
            numbering and (self.flip_rows != self.orientation.startswith("B")),
            numbering and (self.flip_columns != self.orientation.endswith("R")), self.threshold,
        )

    def annotations(self, slide_id: str = "", *, include_missing: bool = False) -> tuple[AnnotationRecord, ...]:
        return tuple(c.annotation(slide_id) for c in self.cores if include_missing or not c.missing)

    def _measure(self, core: TMACore, center: XY, *, classify: bool = False) -> TMACore:
        diameter = self.diameter_mm * 1000
        fraction = self._tissue.fraction(center, diameter) if self._tissue else core.tissue_fraction
        missing = fraction < .08 if classify and self._tissue else core.missing
        return replace(core, center_um=center, diameter_um=diameter, tissue_fraction=fraction, missing=missing)

    def edited(self, *, labels: Mapping[str, str] | None = None, **changes: Any) -> TMAGridPlan:
        """Rebuild from physical lattice offsets. Numbering never moves a specimen."""
        plan = replace(self, **changes)
        positions, ids, previous = plan.spec(), plan.spec(True), self.spec()
        old = {(c.row, c.col): c for c in self.cores}
        if labels is None:
            labels = {c.core_id: c.sample_label for c in self.cores}
        result = []
        for row in range(plan.rows):
            for col in range(plan.cols):
                key = ids.core_id(row, col)
                x, y = positions.center_um(row, col, pitch_um=(plan.pitch_x_um, plan.pitch_y_um))
                core = old.get((row, col))
                if core is not None:
                    ox, oy = previous.center_um(row, col, pitch_um=(self.pitch_x_um, self.pitch_y_um))
                    center = (core.center_um[0]+(x-ox), core.center_um[1]+(y-oy))
                    if center != core.center_um or self.diameter_mm != plan.diameter_mm:
                        core = plan._measure(core, center)
                else:
                    core = plan._measure(TMACore(row, col, key, (x, y), plan.diameter_mm*1000), (x, y), classify=True)
                result.append(replace(core, core_id=key, sample_label=labels.get(key, "")))
        return replace(plan, cores=tuple(result))

    def moved(self, index: int | None, dx: float, dy: float) -> TMAGridPlan:
        if index is None:
            return self.edited(origin_um=(self.origin_um[0]+dx, self.origin_um[1]+dy))
        cores = list(self.cores)
        x, y = cores[index].center_um
        cores[index] = self._measure(cores[index], (x+dx, y+dy))
        return replace(self, cores=tuple(cores))

    def toggle(self, index: int) -> TMAGridPlan:
        cores = list(self.cores)
        cores[index] = replace(cores[index], missing=not cores[index].missing)
        return replace(self, cores=tuple(cores))


def _check(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消 TMA 检测。")


def _thumbnail(reader: SlideReader, cancel: Event | None) -> tuple[Array, int]:
    info = reader.info
    levels = [i for i, size in enumerate(info.sizes) if max(size) <= 1600]
    if not levels:
        raise ValueError("缺少长边 ≤ 1600 px 的金字塔层，请先转换为金字塔切片。")
    level = max(levels, key=lambda i: max(info.sizes[i]))
    w, h = info.sizes[level]
    channels = len(info.channels)
    # Keep even many-channel fluorescence bounded, normalizing each plane only once.
    shape = (h, w, 3) if info.composite else (h, w, channels)
    dtype = np.dtype("uint8") if info.composite else info.dtype
    if math.prod(shape)*dtype.itemsize > 64 * 1024**2:
        raise ValueError("缩略图通道数过多，请先减少通道。")
    data = np.empty(shape, dtype=dtype)
    step = max(1, MAX_DECODE_BYTES // (w * channels * info.dtype.itemsize))
    for y in range(0, h, step):
        _check(cancel)
        block = reader.read_region(level, 0, y, w, min(step, h-y))
        if info.composite:
            data[y:y+step] = np.clip(block[:, :, :3].astype(np.float32) * (255 / info.white), 0, 255)
        else:
            # Preserve low-bit signals in 16-bit fluorescence until normalization.
            data[y:y+step] = block
    return data, level


def _foreground(data: Array, composite: bool, threshold: float | None) -> tuple[Array, float]:
    if composite:
        valid = data.max(axis=2) > 8
        if not valid.any():
            raise ValueError("没有有效白光扫描区。")
        white = np.percentile(data[valid], 90, axis=0).astype(np.float32)
        rgb = data.astype(np.float32)
        delta = np.maximum(white-rgb, 0)
        saturation = np.ptp(rgb, axis=2)
        score = .5 * delta.mean(axis=2) + .5 * np.sqrt(np.mean(delta**2, axis=2)) + .35 * saturation
        background = np.percentile(score[valid], 25)
        automatic = float(np.clip(background+6, 4, 35))
        score[~valid] = 0
    else:
        score = np.zeros(data.shape[:2], dtype=np.float32)
        for plane in data.transpose(2, 0, 1):
            low, high = np.percentile(plane, [20, 99.8])
            if high > low:
                scaled = (plane.astype(np.float32)-float(low)) * (255 / float(high-low))
                np.maximum(score, scaled, out=score)
        automatic = float(np.clip(np.percentile(score, 50)*2, 28, 155))
    cutoff = automatic if threshold is None else threshold
    if not 0 <= cutoff <= 255:
        raise ValueError("组织响应阈值应在 0–255 之间。")
    return score > cutoff, cutoff


def _candidates(tissue: _Tissue) -> tuple[Array, float]:
    sx, sy = tissue.pixel_um
    shape = ndi.binary_fill_holes(ndi.binary_closing(tissue.mask, iterations=2))
    labels, count = ndi.label(shape)
    areas = np.bincount(labels.ravel())
    # Reject scratches and black frame edges before estimating a typical core.
    indices = []
    for i, bounds in enumerate(ndi.find_objects(labels, max_label=count), 1):
        if bounds is None:
            continue
        y, x = bounds
        w, h = x.stop-x.start, y.stop-y.start
        if (areas[i] >= 12 and .32 < w*sx/(h*sy) < 3 and areas[i] > .26*w*h
                and 0.06e6 <= areas[i]*sx*sy <= 7e6):
            indices.append(i)
    if len(indices) < 4:
        raise ValueError("未找到足够组织芯，请调整阈值或改用 TMA 快捷点位。")
    ds = 2*np.sqrt(areas[indices]*sx*sy/math.pi)
    typical = np.percentile(ds, 70)
    keep = (ds > .5*typical) & (ds < 1.5*typical)
    centers = np.asarray(ndi.center_of_mass(shape, labels, np.asarray(indices)[keep]))
    if len(centers) < 4:
        raise ValueError("组织芯大小不一致，请调整阈值。")
    return (centers[:, ::-1]+.5) * np.array([sx, sy]), float(np.median(ds[keep]))


def _angle(points: Array) -> float:
    _, neighbours = cKDTree(points).query(points, k=min(6, len(points)))
    delta = points[neighbours[:, 1:]] - points[:, None, :]
    angles = (np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))+45) % 90 - 45
    axial = angles[np.abs(angles) < 23]
    if len(axial) < 2:
        raise ValueError("无法确定 TMA 主轴方向。")
    return float(np.median(axial))


def _axis(values: Array, diameter: float, requested: int | None) -> tuple[float, float, int]:
    ordered = np.sort(values)
    bands = np.split(ordered, np.flatnonzero(np.diff(ordered) > diameter*.45)+1)
    support = np.array([len(b) for b in bands])
    # A fiducial outside a dense lattice must not generate an extra row of Miss.
    minimum = max(1, math.ceil(float(np.percentile(support, 75))*.28))
    centers = np.array([np.median(b) for b in bands if len(b) >= minimum])
    if len(centers) < 2:
        raise ValueError("无法识别行列间距，请调整阈值。")
    gaps = np.diff(centers)
    pitch = np.median(gaps)
    indices = np.r_[0, np.cumsum(np.maximum(1, np.rint(gaps/pitch)))]
    step, origin = np.polyfit(indices, centers, 1)
    return float(origin), float(step), int(indices[-1]+1) if requested is None else requested


def detect_tma_grid(
    reader: SlideReader, coordinates: SlideCoordinateSystem, *, threshold: float | None = None,
    diameter_mm: float | None = None, rows: int | None = None, cols: int | None = None,
    cancel: Event | None = None, progress: Callable[[int, str], None] | None = None,
) -> TMAGridPlan:
    def stage(percent: int, message: str) -> None:
        _check(cancel)
        if progress:
            progress(percent, message)

    if not coordinates.calibrated:
        raise ValueError("请先校准切片微米/像素。")
    stage(5, "读取低倍率切片")
    data, level = _thumbnail(reader, cancel)
    stage(25, "分离组织与扫描背景")
    mask, cutoff = _foreground(data, reader.info.composite, threshold)
    tissue = _Tissue(mask, coordinates.pixel_to_um(*reader.info.scales[level]))
    stage(55, "提取独立组织芯")
    points, diameter = _candidates(tissue)
    stage(75, "估算阵列方向与间距")
    angle = _angle(points)
    t = math.radians(angle)
    rotation = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    aligned = points @ rotation
    x, dx, nx = _axis(aligned[:, 0], diameter, cols)
    y, dy, ny = _axis(aligned[:, 1], diameter, rows)
    origin = rotation @ [x, y]
    if diameter_mm is None:
        diameter_mm = min(DIAMETERS, key=lambda d: abs(d*1000-diameter))
    plan = TMAGridPlan(ny, nx, (float(origin[0]), float(origin[1])), dx, dy, diameter_mm, angle, threshold=cutoff, _tissue=tissue)
    grid = plan.spec()
    tree = cKDTree(points)
    cores = []
    for row in range(ny):
        stage(80+int(19*row/ny), "逐芯精定位")
        for col in range(nx):
            cx, cy = grid.center_um(row, col, pitch_um=(dx, dy))
            distance, index = tree.query((cx, cy))
            if distance < .46 * min(dx, dy):
                cx, cy = map(float, points[index])
            core = TMACore(row, col, grid.core_id(row, col), (cx, cy), diameter_mm*1000)
            cores.append(plan._measure(core, core.center_um, classify=True))
    stage(100, "检测完成")
    return replace(plan, cores=tuple(cores))


def load_tma_map(path: Path) -> dict[str, str]:
    """Read a header-first matrix or list without converting literal labels (e.g. NA)."""
    import pandas as pd

    if path.suffix.lower() == ".xlsx":
        table = pd.read_excel(path, header=None, keep_default_na=False, dtype=str)
    elif path.suffix.lower() == ".csv":
        table = pd.read_csv(path, header=None, keep_default_na=False, dtype=str, encoding="utf-8-sig")
    else:
        raise ValueError("请使用 .xlsx 或 .csv 排布表。")
    if table.empty or table.shape[1] < 2:
        raise ValueError("排布表至少需要两列。")
    rows = iter(table.itertuples(index=False, name=None))
    headers = [str(v).strip() for v in next(rows)]
    keys = [re.sub(r"[\s_-]", "", h.lower()) for h in headers]
    position = next((i for i, v in enumerate(keys) if v in ("coreid", "position", "芯位", "位置")), None)
    output: dict[str, str] = {}

    def add(key: str, label: str) -> None:
        key = key.strip().upper()
        if not label.strip():
            return
        if not re.fullmatch("[A-Z]+[1-9][0-9]*", key) or key in output:
            raise ValueError(f"无效或重复的 TMA 芯位：{key}")
        output[key] = label.strip()

    if position is not None:
        fields = [i for i, v in enumerate(keys) if v.startswith(("sample", "group", "样本", "分组", "label"))]
        if not fields:
            fields = [i for i in range(len(keys)) if i != position]
        for row in rows:
            add(str(row[position]), " / ".join(str(row[i]).strip() for i in fields if str(row[i]).strip()))
    else:
        if not all(re.fullmatch("[1-9][0-9]*", v) for v in headers[1:]):
            raise ValueError("排布表需要 CoreID / Position 列，或 A、B 行头和 1、2 列头。")
        for row in rows:
            for col, value in zip(headers[1:], row[1:], strict=True):
                add(str(row[0]).strip()+col, str(value))
    if not output:
        raise ValueError("排布表中没有样本标签。")
    return output


def export_tma_summary_csv(
    path: Path, cores: Iterable[TMACore], annotations: Iterable[AnnotationRecord] = (),
    dataset_xy: Array | None = None, point_markers: Iterable[PointMarkerRecord] = (), *, scope_id: str | None = None,
) -> None:
    """One row per physical position, including Miss. Empty counts mean no cell data."""
    points = np.asarray([(r.x_um, r.y_um) for r in point_markers], dtype=float).reshape(-1, 2)
    records = {r.name: r for r in annotations if r.role == "TMA"}

    def index(xy: Array) -> cKDTree:
        return cKDTree(xy[np.isfinite(xy).all(axis=1)])

    cells = index(np.asarray(dataset_xy, dtype=float).reshape(-1, 2)) if dataset_xy is not None else None
    markers = index(points)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("core_id", "row", "col", "status", "sample_label", "center_x_um", "center_y_um",
                         "diameter_mm", "area_mm2", "tissue_fraction", "cell_count", "cell_density_per_mm2",
                         "point_marker_count", "annotation_id"))
        for core in cores:
            radius = core.diameter_um / 2
            area = math.pi * (radius/1000)**2
            record = records.get(core.core_id)
            if record and (math.dist(record.geometry.centroid.coords[0], core.center_um) > .01
                           or abs(record.geometry.bounds[2]-record.geometry.bounds[0]-core.diameter_um) > .01):
                # Clipping shifts the centroid. Compare the expected disk within the retained bounds.
                disk = Point(core.center_um).buffer(radius, quad_segs=48)
                clipped = disk.intersection(record.geometry.envelope)
                if (record.annotation_kind != "tma_core" or not clipped.area
                        or clipped.symmetric_difference(record.geometry).area > .01 * radius):
                    record = None
            measured = scope_id is None or (record is not None and record.annotation_id == scope_id)
            count = None
            if cells is not None and measured and not core.missing:
                count = int(cells.query_ball_point(core.center_um, radius, return_length=True))
            manual = None if core.missing else int(markers.query_ball_point(core.center_um, radius, return_length=True))
            writer.writerow((core.core_id, core.row+1, core.col+1, "Miss" if core.missing else "Valid",
                             csv_literal(core.sample_label), *core.center_um, core.diameter_um/1000, area,
                             core.tissue_fraction, count, None if count is None else count/area,
                             manual, csv_literal(record.annotation_id) if record else ""))
