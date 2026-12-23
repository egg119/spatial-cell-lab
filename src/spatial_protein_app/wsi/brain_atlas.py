"""Offline coronal atlas projection and registration. All geometry is in µm."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Event
from typing import Any
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from shapely import build_area, intersects_xy, make_valid
from shapely.geometry import MultiLineString

from .drawing_tools import polygonal
from .extensions import AnnotationRecord, PointMarkerRecord
from .readers import MAX_DECODE_BYTES, SlideCoordinateSystem, SlideReader

Array = np.ndarray[Any, Any]
XY = tuple[float, float]
Key = tuple[str, int]
Pair = tuple[XY, XY]
SIDES = ("Left", "Right")
MODES = ("fill_and_outline", "outline", "fill")
HEMISPHERES = ("bilateral", "left", "right")
LEVELS = ("fine", "mid", "coarse")


@dataclass(frozen=True)
class BrainAtlasPack:
    manifest: dict[str, Any]
    structures: dict[int, dict[str, Any]]
    template: Array
    labels: Array
    label_ids: Array


class AtlasLibrary:
    def __init__(self, root: Path | None = None) -> None:
        if root is None:
            folder = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3]))
            if getattr(sys, "frozen", False) and (Path(sys.executable).parent / "reference_data/atlases").is_dir():
                folder = Path(sys.executable).parent
            root = Path(os.environ.get("SPATIAL_ATLAS_DIR", folder / "reference_data/atlases"))
        self.root = root
        self.manifests: dict[str, dict[str, Any]] = {}
        self._packs: dict[str, BrainAtlasPack] = {}
        for path in sorted(root.glob("*/manifest.json")):
            try:
                meta = json.loads(path.read_text(encoding="utf8"))
                if (
                    isinstance(meta, dict)
                    and meta.get("atlas_id") == path.parent.name
                    and meta.get("plane") == "coronal"
                    and isinstance(meta.get("display_name"), str)
                    and type(meta.get("slice_count")) is int
                    and 0 < meta["slice_count"] <= 4096
                ):
                    self.manifests[path.parent.name] = meta
            except (OSError, ValueError):
                continue

    def load(self, atlas_id: str) -> BrainAtlasPack:
        if atlas_id not in self.manifests:
            raise ValueError(f"未安装本地图谱 {atlas_id}，请运行 tools/build_brain_atlas_packs.py。")
        if atlas_id not in self._packs:
            directory = self.root / atlas_id
            meta = self.manifests[atlas_id]
            try:
                nodes = {r["id"]: r for r in json.loads((directory / "structures.json").read_text(encoding="utf8"))}
                with np.load(directory / "slices.npz", allow_pickle=False) as src:
                    gray, labels, ids = src["template"], src["labels"], src["label_ids"]
                if (
                    gray.ndim != 3
                    or gray.shape != labels.shape
                    or not 0 < gray.shape[0] == meta["slice_count"] == len(meta["ap_mm"])
                    or gray.dtype != np.uint8
                    or labels.dtype != np.uint16
                    or ids.ndim != 1
                    or ids.dtype != np.int32
                    or max(gray.shape[1:]) > 1024
                    or not 0 < meta["midline_x_px"] < gray.shape[2]
                    or not 0 < meta["pixel_size_um"]
                    or labels.max() >= len(ids)
                    or ids[0] != 0
                    or set(ids[1:]) - nodes.keys()
                ):
                    raise ValueError("切面、索引或校准不一致")
                self._packs[atlas_id] = BrainAtlasPack(meta, nodes, gray, labels, ids)
            except (KeyError, IndexError, OSError, ValueError, TypeError, BadZipFile, EOFError) as exc:
                raise ValueError(f"请重新构建图谱 {atlas_id}：{exc}") from exc
        return self._packs[atlas_id]


@dataclass(frozen=True)
class AtlasSliceView:
    pack: BrainAtlasPack
    slice_index: int
    hemisphere: str
    granularity: str
    template: Array
    label_id: Array
    hemispheres: Array
    visible: tuple[Key, ...]

    @property
    def pixel_size_um(self) -> float:
        return float(self.pack.manifest["pixel_size_um"])

    @property
    def ap_mm(self) -> float:
        return float(self.pack.manifest["ap_mm"][self.slice_index])

    def path(self, key: int) -> tuple[str, ...]:
        nodes = self.pack.structures
        return tuple(nodes[k]["acronym"] for k in nodes[key]["structure_id_path"])

    def mask(self, key: Key) -> Array:
        return np.asarray((self.label_id == key[1]) & (self.hemispheres == SIDES.index(key[0])))


def extract_coronal_slice(
    pack: BrainAtlasPack, slice_index: int, *, hemisphere: str = "bilateral", granularity: str = "fine"
) -> AtlasSliceView:
    if hemisphere not in HEMISPHERES or granularity not in LEVELS or not 0 <= slice_index < len(pack.labels):
        raise ValueError("切面编号、半球或脑区粒度无效。")
    mid = pack.manifest["midline_x_px"]
    crop = {"bilateral": slice(None), "left": slice(None, mid), "right": slice(mid, None)}[hemisphere]
    lut = np.array([pack.structures[i][granularity + "_id"] if i else 0 for i in pack.label_ids], dtype=np.int32)
    labels = lut[pack.labels[slice_index, :, crop]]
    side = (np.arange(pack.labels.shape[2])[crop] >= mid).astype(np.uint8)
    keys = tuple((name, int(i)) for k, name in enumerate(SIDES) for i in np.unique(labels[:, side == k]) if i)
    return AtlasSliceView(
        pack, slice_index, hemisphere, granularity, pack.template[slice_index, :, crop], labels, np.broadcast_to(side, labels.shape), keys
    )


@dataclass(frozen=True)
class AtlasTransform:
    tx_um: float = 0.0
    ty_um: float = 0.0
    angle_deg: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    flip_x: bool = False
    flip_y: bool = False
    control_points: tuple[Pair, ...] = ()
    tps_smoothing: float = 0.0

    def __post_init__(self) -> None:
        if not (
            0 < self.scale_x <= 1000
            and 0 < self.scale_y <= 1000
            and 0 <= self.tps_smoothing <= 1e12
            and all(math.isfinite(v) for v in (self.angle_deg, self.tx_um, self.ty_um))
            and len(self.control_points) <= 128
        ):
            raise ValueError("图谱变换参数无效（最多 128 对控制点）。")
        if self.control_points:
            a = np.asarray(self.control_points, dtype=float)
            if a.shape != (len(self.control_points), 2, 2) or not np.isfinite(a).all():
                raise ValueError("控制点须为有限的二维微米坐标。")

    @cached_property
    def matrix(self) -> Array:
        t = math.radians(self.angle_deg)
        rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        return np.asarray(rot * np.array([self.scale_x * (-1 if self.flip_x else 1), self.scale_y * (-1 if self.flip_y else 1)]))

    def base(self, xy: Array) -> Array:
        return np.asarray(xy) @ self.matrix.T + [self.tx_um, self.ty_um]

    @cached_property
    def splines(self) -> tuple[RBFInterpolator, RBFInterpolator] | None:
        if len(self.control_points) < 3:
            return None
        points = np.asarray(self.control_points, dtype=float)
        a, b = self.base(points[:, 0]), points[:, 1]
        for cloud in (a, b):
            if len(np.unique(cloud, axis=0)) < len(cloud) or np.linalg.matrix_rank(cloud - cloud.mean(0)) < 2:
                return None
        try:
            f = RBFInterpolator(a, b - a, kernel="thin_plate_spline", smoothing=self.tps_smoothing)
            g = RBFInterpolator(b, a - b, kernel="thin_plate_spline", smoothing=self.tps_smoothing)
            # A reflected or locally collapsed elastic field is unsafe. Affine flips remain explicit.
            x, y = np.linspace(a.min(0), a.max(0), 13).T
            q = np.vstack((a, np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)))
            d = f(q)
            jac = np.stack([(f(q + step) - d) / 0.01 for step in np.eye(2) * 0.01], axis=2) + np.eye(2)
            if not np.isfinite(jac).all() or np.linalg.det(jac).min() < 0.01:
                return None
            return f, g
        except (ValueError, np.linalg.LinAlgError):
            return None

    def atlas_to_slide(self, xy_um: Array) -> Array:
        p = self.base(xy_um)
        if self.splines:
            p += self.splines[0](p.reshape(-1, 2)).reshape(p.shape)
        return p

    def slide_to_atlas(self, xy_um: Array) -> Array:
        point = np.asarray(xy_um, dtype=float)
        if point.size and self.splines:
            f, g = self.splines
            target = point.reshape(-1, 2)
            base = target + g(target)
            for _ in range(5):
                delta = f(base)
                error = base + delta - target
                if np.max(np.abs(error), initial=0.0) < 0.0001:
                    break
                jac = np.stack([(f(base + step) - delta) / 0.01 for step in np.eye(2) * 0.01], axis=2) + np.eye(2)
                if not np.isfinite(jac).all() or np.linalg.det(jac).min() < 0.001:
                    break
                base -= np.linalg.solve(jac, error[..., None])[..., 0]
            point = base.reshape(point.shape)
        return (point - [self.tx_um, self.ty_um]) @ np.linalg.inv(self.matrix).T


def _guard(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消图谱配准。")


def _tissue(reader: SlideReader, co: SlideCoordinateSystem, cancel: Event | None) -> tuple[Array, XY]:
    info = reader.info
    levels = [i for i, size in enumerate(info.sizes) if max(size) <= 1024]
    if not co.calibrated:
        raise ValueError("需要已校准的切片。")
    level = max(levels, key=lambda i: max(info.sizes[i])) if levels else len(info.sizes) - 1
    width, height = info.sizes[level]
    stride = math.ceil(max(width, height) / 1024)
    overview = getattr(reader, "sampled_overview", None)
    _guard(cancel)
    preview = overview(cancel) if not levels and callable(overview) else None
    if preview is not None:
        h, w = preview.shape[:2]
        stride = math.ceil(max(width, height) / max(w, h))
    else:
        w, h = math.ceil(width / stride), math.ceil(height / stride)
    score = np.zeros((h, w), dtype=np.float32)
    side = math.isqrt(MAX_DECODE_BYTES // (len(info.channels) * info.dtype.itemsize))
    step = max(1, min(1024, side) // stride)
    for y in range(0, h, step):
        for x in range(0, w, step):
            _guard(cancel)
            if preview is not None:
                raw = preview[y:y+step, x:x+step]
            else:
                rw = (min(step, w-x)-1)*stride + 1
                rh = (min(step, h-y)-1)*stride + 1
                raw = reader.read_region(level, x*stride, y*stride, rw, rh)[::stride, ::stride]
            if info.composite:
                rgb = raw[:, :, :3].astype(np.float32) / info.white
                score[y:y+step, x:x+step] = np.where(rgb.max(2) > 0.035, 1 - rgb.mean(2), 0.0)
            else:
                score[y:y+step, x:x+step] = raw.max(2)
    samples = score[score > 0]
    if len(samples) < 50:
        raise ValueError("未发现足够的组织信号。")
    lo, hi = np.percentile(samples, [10, 99])
    cutoff = max(0.075, lo + 0.12 * (hi - lo)) if info.composite else min(0.6 * hi, lo + 0.24 * (hi - lo))
    mask = ndi.binary_fill_holes(ndi.binary_closing(score >= cutoff, iterations=3))
    codes, _ = ndi.label(mask)
    areas = np.bincount(codes.ravel())
    areas[0] = 0
    if areas.max() < 20:
        raise ValueError("未找到可配准的组织轮廓。")
    return areas[codes] >= areas.max() * 0.18, co.pixel_to_um(info.scales[level][0]*stride, info.scales[level][1]*stride)


def auto_coarse_align(
    reader: SlideReader, coordinates: SlideCoordinateSystem, slice_view: AtlasSliceView, *, cancel: Event | None = None
) -> AtlasTransform:
    """PCA and projected bounds seed an IoU search. Never assumes anatomical laterality."""
    _guard(cancel)
    mask, pixel = _tissue(reader, coordinates, cancel)
    source = slice_view.label_id != 0
    src = (np.argwhere(source)[:, ::-1] + 0.5) * slice_view.pixel_size_um
    dst = (np.argwhere(mask)[:, ::-1] + 0.5) * np.asarray(pixel)
    if len(src) < 10:
        raise ValueError("当前切面没有足够的标注，请切换 AP 深度。")

    def angle(points: Array) -> float:
        axis = np.linalg.eigh(np.cov(points.T))[1][:, 1]
        return math.degrees(math.atan2(*axis[::-1]))

    # Compare on a compact slide-space grid including margins for spill outside tissue.
    low, high = dst.min(0), dst.max(0)
    xx, yy = np.linspace(low - 0.15 * (high - low), high + 0.15 * (high - low), 144).T
    sample = np.stack(np.meshgrid(xx, yy), axis=-1).reshape(-1, 2)
    actual = ndi.map_coordinates(mask, (sample / np.asarray(pixel) - 0.5).T[::-1], order=0)
    best_score = -1.0
    best = AtlasTransform()
    for flip in (False, True):
        initial = angle(dst) - angle(src) * (-1 if flip else 1)
        for offset in (0.0, 180.0, -12.0, 12.0, 168.0, 192.0, -initial, 180 - initial):
            _guard(cancel)
            degrees = (initial + offset + 180) % 360 - 180
            rot = AtlasTransform(angle_deg=degrees, flip_x=flip).matrix
            scale = np.ptp(dst @ rot, axis=0) / np.maximum(np.ptp(src, axis=0), 1)
            scale = np.clip(scale, 0.01, 100)
            tx, ty = dst.mean(0) - rot @ (scale * src.mean(0))
            candidate = AtlasTransform(float(tx), float(ty), degrees, float(scale[0]), float(scale[1]), flip)
            pos = candidate.slide_to_atlas(sample) / slice_view.pixel_size_um - 0.5
            inside = ndi.map_coordinates(source, pos.T[::-1], order=0)
            iou = np.count_nonzero(actual & inside) / max(1, int(np.count_nonzero(actual | inside)))
            if iou > best_score:
                best_score, best = float(iou), candidate
    return best


@dataclass(frozen=True)
class AtlasHit:
    structure_id: int
    acronym: str
    name: str
    path: tuple[str, ...]
    hemisphere: str


def lookup_region_at_um(slice_view: AtlasSliceView, transform: AtlasTransform, x_um: float, y_um: float) -> AtlasHit | None:
    xy = transform.slide_to_atlas(np.array([x_um, y_um])) / slice_view.pixel_size_um
    h, w = slice_view.label_id.shape
    if not (0 <= xy[0] < w and 0 <= xy[1] < h):
        return None
    x, y = map(int, xy)
    i = int(slice_view.label_id[y, x])
    if not i:
        return None
    node = slice_view.pack.structures[i]
    return AtlasHit(i, node["acronym"], node["name"], slice_view.path(i), SIDES[slice_view.hemispheres[y, x]])


@dataclass(frozen=True)
class AtlasRenderedOverlay:
    rgba: Array
    extent_um: tuple[float, float, float, float]
    centroids_um: dict[Key, XY]
    label_positions_um: dict[Key, XY]


def render_atlas_overlay(
    slice_view: AtlasSliceView,
    transform: AtlasTransform,
    *,
    mode: str = "fill_and_outline",
    show_labels: bool = True,
    max_side: int = 1024,
    show_template: bool = False,
) -> AtlasRenderedOverlay:
    if mode not in MODES or not 2 <= max_side <= 1024:
        raise ValueError("无效的脑图谱预览模式或尺寸。")
    view = slice_view
    ph, pw = view.label_id.shape
    px = view.pixel_size_um
    grid = np.stack(np.meshgrid(np.linspace(0, pw * px, 49), np.linspace(0, ph * px, 49)), axis=-1)
    projected = transform.atlas_to_slide(grid.reshape(-1, 2))
    lo, hi = projected.min(0), projected.max(0)
    w, h = np.maximum(2, np.rint((hi - lo) * max_side / max(hi - lo)).astype(int))
    # Invert only a bounded mesh, then interpolate its sampling coordinates, never the IDs.
    step = (hi - lo) / [w, h]
    ax, ay = np.linspace(lo + step / 2, hi - step / 2, 73 if transform.splines else 2).T
    samples = np.stack(np.meshgrid(ax, ay), axis=-1)
    coords = transform.slide_to_atlas(samples) / px
    x, y = (ndi.zoom(c, (h / len(ay), w / len(ax)), order=1, output=np.float32) for c in coords.transpose(2, 0, 1))
    valid = (x >= 0) & (x < pw) & (y >= 0) & (y < ph)
    ix, iy = np.clip(x, 0, pw - 1).astype(int), np.clip(y, 0, ph - 1).astype(int)
    ids, inv = np.unique(view.label_id, return_inverse=True)
    palette = np.zeros((len(ids), 3), np.uint8)
    for i, sid in enumerate(ids):
        if sid:
            palette[i] = list(bytes.fromhex(view.pack.structures[sid]["rgb_hex"].lstrip("#")))
    codes = inv.reshape(ph, pw)[iy, ix]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    present = valid & (ids[codes] != 0)
    if show_template:
        gray = view.template[iy, ix]
        rgba[:, :, :3] = gray[:, :, None]
        rgba[:, :, 3] = np.where(valid & (gray > 0), 195, 0)
    if mode != "outline":
        color = palette[codes]
        if show_template:
            color = (color * 0.6 + rgba[:, :, :3] * 0.4).astype(np.uint8)
        rgba[:, :, :3] = color
        rgba[present, 3] = 145
    if mode != "fill":
        separate = np.where(present, codes * 2 + 1 + view.hemispheres[iy, ix], 0)
        boundary = present & (ndi.maximum_filter(separate, 3) != ndi.minimum_filter(separate, 3))
        rgba[boundary, :3] = palette[codes[boundary]]
        rgba[boundary, 3] = 255
    centroids: dict[Key, XY] = {}
    positions: dict[Key, XY] = {}
    for key in view.visible:
        yx = np.argwhere(view.mask(key))
        mean = yx.mean(0)
        point = transform.atlas_to_slide((mean[::-1] + 0.5) * px)
        centroids[key] = float(point[0]), float(point[1])
        if show_labels:
            # The centroid of a crescent (e.g. CA1) can lie in a different region.
            nearest = yx[np.argmin(((yx - mean) ** 2).sum(1))]
            anchor = transform.atlas_to_slide((nearest[::-1] + 0.5) * px)
            positions[key] = float(anchor[0]), float(anchor[1])
    return AtlasRenderedOverlay(rgba, (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])), centroids, positions)


def vectorize_atlas_regions(
    slice_view: AtlasSliceView, transform: AtlasTransform, selected_keys: Iterable[Key] | None = None, *, simplify_tol_um: float = 2.0
) -> tuple[AnnotationRecord, ...]:
    from skimage.measure import find_contours

    view = slice_view
    selected = set(view.visible if selected_keys is None else selected_keys)
    records = []
    for key in view.visible:
        if key not in selected:
            continue
        side, sid = key
        node = view.pack.structures[sid]
        rings = find_contours(np.pad(view.mask(key), 1), 0.5)  # type: ignore[no-untyped-call]
        paths = [transform.atlas_to_slide((ring[:, ::-1] - 0.5) * view.pixel_size_um) for ring in rings]
        geom = polygonal(make_valid(build_area(MultiLineString(paths))))
        if geom is not None:
            geom = polygonal(geom.simplify(simplify_tol_um, preserve_topology=True))
        if geom is None or geom.area <= 0:
            raise ValueError(f"{side} {node['acronym']} 轮廓异常，请检查控制点。")
        note = (
            f"{node['name']} · {' > '.join(view.path(sid))} · AP {view.ap_mm:+.3f} mm · "
            f"{view.pack.manifest['atlas_id']} · {side} · ID {sid}"
        )
        records.append(
            AnnotationRecord(
                uuid4().hex,
                f"{side[0]}-{node['acronym']}",
                "Atlas",
                geom,
                node["rgb_hex"],
                note=note,
                drawn=True,
                annotation_kind="atlas_region",
            )
        )
    return tuple(records)


def export_atlas_region_stats_csv(
    path: Path,
    annotations: Iterable[AnnotationRecord],
    slice_view: AtlasSliceView,
    dataset: Any,
    point_markers: Iterable[PointMarkerRecord] | None = None,
) -> None:
    from .project_io import csv_literal

    nodes = slice_view.pack.structures
    frame = dataset.frame if dataset is not None else None
    channels = [s for s in frame if s.startswith("CellMean_")] if frame is not None else []
    points = np.asarray([(p.x_um, p.y_um) for p in (point_markers or ())]).reshape(-1, 2)
    scope = dataset.metadata.get("active_roi_id") if dataset is not None else None
    if frame is not None:
        xy = frame[[dataset.x_column, dataset.y_column]].to_numpy(dtype=float)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "atlas_id",
                "ap_mm",
                "hemisphere",
                "structure_id",
                "acronym",
                "name",
                "parent_acronym",
                "area_um2",
                "area_mm2",
                "cell_count",
                "cell_density_per_mm2",
                "point_marker_count",
                *(csv_literal("Mean_" + s[9:]) for s in channels),
            ]
        )
        for record in annotations:
            if record.annotation_kind != "atlas_region":
                continue
            if not record.note:
                continue
            parts = record.note.rsplit(" · ", 2)
            if len(parts) < 2 or parts[-2] not in SIDES or not parts[-1].startswith("ID "):
                continue
            try:
                sid = int(parts[-1][3:])
            except ValueError:
                continue
            node = nodes.get(sid)
            side = parts[-2]
            area = record.area_um2 / 1e6
            if not node or not {"name", "acronym"} <= node.keys() or not math.isfinite(area) or area <= 0:
                continue
            parent_id = node.get("parent_id")
            parent = nodes.get(parent_id, {}) if isinstance(parent_id, int) else {}
            count = None
            means: list[float | None] = [None] * len(channels)
            if frame is not None and (not scope or record.annotation_id == scope):
                include = intersects_xy(record.geometry, xy[:, 0], xy[:, 1])
                count = int(np.count_nonzero(include))
                for j, col in enumerate(channels):
                    values = frame.loc[include, col].to_numpy(dtype=float)
                    valid = values[np.isfinite(values)]
                    if len(valid):
                        means[j] = float(valid.mean())
            markers = int(np.count_nonzero(intersects_xy(record.geometry, points[:, 0], points[:, 1])))
            writer.writerow(
                [
                    csv_literal(s)
                    for s in (
                        slice_view.pack.manifest["atlas_id"],
                        slice_view.ap_mm,
                        side,
                        sid,
                        node["acronym"],
                        node["name"],
                        parent.get("acronym", ""),
                        record.area_um2,
                        area,
                        count,
                        count / area if count is not None else None,
                        markers,
                        *means,
                    )
                ]
            )


@dataclass(frozen=True)
class AtlasRegistration:
    view: AtlasSliceView
    transform: AtlasTransform
    render_mode: str = "fill_and_outline"
    show_labels: bool = True
    show_template: bool = False

    def render(self, max_side: int = 900) -> AtlasRenderedOverlay:
        return render_atlas_overlay(
            self.view,
            self.transform,
            mode=self.render_mode,
            show_labels=self.show_labels,
            max_side=max_side,
            show_template=self.show_template,
        )
