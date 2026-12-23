"""Explicit, in-process contracts for later WSI stages; no plug-in discovery."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import cos, isfinite, pi, radians, sin, sqrt
from pathlib import Path
from threading import Event
from typing import Any, Literal, Protocol, TypeAlias

import numpy as np
import pandas as pd
from shapely import get_coordinates
from shapely.affinity import affine_transform
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.wsi.readers import Pixels, SlideReader

Affine: TypeAlias = tuple[float, float, float, float, float, float]
PluginCategory: TypeAlias = Literal['analysis', 'annotation', 'visualization', 'utility']


class PluginStatus(StrEnum):
    ACTIVE = 'active'
    RESERVED = 'reserved'


@dataclass(frozen=True, slots=True)
class Plugin:
    plugin_id: str
    title: str
    phase_label: str
    icon_key: str
    category: PluginCategory
    status: PluginStatus
    tooltip: str
    launcher: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        if not self.plugin_id or (self.status == PluginStatus.ACTIVE) != (self.launcher is not None):
            raise ValueError('已启用插件须提供入口；预留插件不能执行任务。')


class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: dict[str, Plugin] = {}

    def register(self, plugin: Plugin) -> None:
        if plugin.plugin_id in self._plugins:
            raise ValueError(f'插件 ID 重复：{plugin.plugin_id}')
        self._plugins[plugin.plugin_id] = plugin

    def plugins(self, category: PluginCategory | None = None) -> tuple[Plugin, ...]:
        return tuple(p for p in self._plugins.values() if category is None or p.category == category)

    def launch(self, plugin_id: str, notice: Callable[[Plugin], None]) -> None:
        plugin = self._plugins[plugin_id]
        if plugin.launcher is None:
            notice(plugin)
        else:
            plugin.launcher()


ANNOTATION_ROLES = ('Tumor', 'ECM', 'Tissue', 'Stroma', 'Normal', 'Vessel', 'Necrosis', 'TMA', 'Custom', 'Atlas')


def valid_color(value: str) -> bool:
    return re.fullmatch(r'#[0-9a-fA-F]{6}', value) is not None


LINEAR_MEASUREMENT = 'linear_measurement'


@dataclass(frozen=True, slots=True)
class AnnotationRecord:
    annotation_id: str
    name: str
    role: str
    geometry: BaseGeometry
    color: str
    visible: bool = True
    note: str = ''
    source_slide_id: str = ''
    fill_opacity: int = 0
    drawn: bool = False
    annotation_kind: str = ''

    def __post_init__(self) -> None:
        if not self.annotation_id or not self.name.strip() or self.role not in ANNOTATION_ROLES:
            raise ValueError('标注需要 ID、名称和有效角色。')
        if (not isinstance(self.annotation_kind,str)
                or self.annotation_kind in ('arrow',LINEAR_MEASUREMENT) and self.geometry.geom_type != 'LineString'
                or self.annotation_kind == LINEAR_MEASUREMENT and len(get_coordinates(self.geometry)) != 2
                or not valid_color(self.color) or type(self.fill_opacity) is not int or not 0 <= self.fill_opacity <= 100
                or self.geometry.is_empty or self.geometry.has_z
                or self.geometry.geom_type not in {'Polygon', 'MultiPolygon', 'LineString', 'Point'}
                or not np.isfinite(get_coordinates(self.geometry)).all()
                or not self.geometry.is_valid):
            raise ValueError('标注需要有效的二维微米几何及 RGB 轮廓色。')

    @property
    def area_um2(self) -> float:
        return float(self.geometry.area)

    @property
    def perimeter_um(self) -> float:
        return float(self.geometry.length)

    @property
    def length_um(self) -> float:
        return float(self.geometry.length) if self.geometry.geom_type == 'LineString' else 0.

    @property
    def equivalent_diameter_um(self) -> float:
        return 2 * sqrt(self.area_um2 / pi)


def map_annotation_geometry(geometry: BaseGeometry, transform: Affine) -> BaseGeometry:
    """Map source µm to target µm; Shapely order (xx, xy, yx, yy, tx, ty)."""
    a, b, d, e, _, _ = transform
    if not all(map(isfinite, transform)) or not isfinite(a*e-b*d) or a*e == b*d:
        raise ValueError('标注映射需要可逆的仿射变换。')
    return affine_transform(geometry, transform)


@dataclass(frozen=True, slots=True)
class PointMarkerCategory:
    name: str
    color: str
    filled: bool
    diameter_um: float
    line_width_px: float = 2.

    def __post_init__(self) -> None:
        if (not self.name.strip() or len(self.name) > 120 or not valid_color(self.color)
                or type(self.filled) is not bool or not 0 < self.diameter_um <= 10000
                or not .2 <= self.line_width_px <= 30):
            raise ValueError('点标记类别需要名称、RGB 颜色和有效的微米直径。')


@dataclass(frozen=True, slots=True)
class PointMarkerRecord:
    marker_id: str
    category: PointMarkerCategory
    x_um: float
    y_um: float
    source_slide_id: str


def marker_table(records: Sequence[PointMarkerRecord]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return a µm table plus field mapping for the existing SpatialDataset importer."""
    columns = ('marker_id', 'x_um', 'y_um', 'CellType', 'slide_id', 'color', 'filled', 'diameter_um')
    if any(not isfinite(r.x_um) or not isfinite(r.y_um) for r in records):
        raise ValueError('点标记坐标须是有限值。')
    frame = pd.DataFrame.from_records(
        [(r.marker_id, r.x_um, r.y_um, r.category.name, r.source_slide_id,
          r.category.color, r.category.filled, r.category.diameter_um) for r in records], columns=columns,
    )
    return frame, {'x': 'x_um', 'y': 'y_um', 'classification_raw': 'CellType', 'sample_id': 'slide_id'}


@dataclass(frozen=True, slots=True)
class TMAGridSpec:
    rows: int
    columns: int
    origin_um: tuple[float, float]
    diameter_mm: float
    rotation_deg: float = 0.
    flip_rows: bool = False
    flip_columns: bool = False
    threshold: float | None = None

    def __post_init__(self) -> None:
        if (min(self.rows, self.columns) < 1 or self.diameter_mm not in (0.6, 1.0, 1.5, 2.0)
                or not all(map(isfinite, (*self.origin_um, self.rotation_deg)))
                or self.threshold is not None and not isfinite(self.threshold)):
            raise ValueError('TMA 网格定义无效。')

    def core_id(self, row: int, column: int) -> str:
        if not (0 <= row < self.rows and 0 <= column < self.columns):
            raise IndexError('TMA 芯位超出网格。')
        row = self.rows - 1 - row if self.flip_rows else row
        column = self.columns - 1 - column if self.flip_columns else column
        label = ''
        row += 1
        while row:
            row, offset = divmod(row - 1, 26)
            label = chr(65 + offset) + label
        return f'{label}{column+1}'

    def center_um(self, row: int, column: int, *, pitch_um: tuple[float, float]) -> tuple[float, float]:
        """Place indexed cores at explicit column/row pitches, not at assumed diameter spacing."""
        self.core_id(row, column)
        if any(not isfinite(p) or p <= 0 for p in pitch_um):
            raise ValueError('TMA 芯位间距须为有限正数。')
        x = (self.columns - 1 - column if self.flip_columns else column) * pitch_um[0]
        y = (self.rows - 1 - row if self.flip_rows else row) * pitch_um[1]
        angle = radians(self.rotation_deg)
        return self.origin_um[0] + x*cos(angle)-y*sin(angle), self.origin_um[1] + x*sin(angle)+y*cos(angle)


@dataclass(frozen=True, slots=True)
class CellLayerOutput:
    """Aligned layer-4 objects and the dataset to offer to ProjectState."""

    contours_um: tuple[BaseGeometry, ...]
    centroids_um: tuple[tuple[float, float], ...]
    dataset: SpatialDataset


CELL_RENDER_MODES = ('points','outline','filled')


@dataclass(frozen=True, slots=True)
class CellSegmentationLayerData:
    """Display-ready slide µm coordinates; polygon rows match centroid rows.

    Module 3 may supply separate membrane and nucleus Polygon/MultiPolygon
    geometries, simple XY vertex arrays, or None per object. No shapes are
    inferred from centroids, and the view never feeds shapes back into analysis.
    """

    centroids_um: np.ndarray[Any, Any]
    class_labels: np.ndarray[Any, Any]
    class_colors: dict[str, str]
    cell_polygons_um: Sequence[Any] | None = None
    nucleus_polygons_um: Sequence[Any] | None = None
    source_kind: Literal['roi_auto_extract','imported_table','module3_segmentation'] = 'imported_table'

    def __post_init__(self) -> None:
        points = np.array(self.centroids_um,dtype=np.float64,copy=True)
        labels = np.array(self.class_labels,dtype=str,copy=True)
        if points.ndim != 2 or points.shape[1] != 2 or labels.shape != (len(points),) or not np.isfinite(points).all():
            raise ValueError('细胞分割层需要有限的 N×2 微米质心和 N 个分类标签。')
        if self.source_kind not in ('roi_auto_extract','imported_table','module3_segmentation'):
            raise ValueError('细胞分割层来源无效。')
        colors = dict(self.class_colors)
        if any(not valid_color(color) for color in colors.values()):
            raise ValueError('分割层分类颜色必须是 #RRGGBB。')
        points.setflags(write=False)
        labels.setflags(write=False)
        object.__setattr__(self,'centroids_um',points)
        object.__setattr__(self,'class_labels',labels)
        object.__setattr__(self,'class_colors',colors)
        for name, outlines in (('cell_polygons_um',self.cell_polygons_um),('nucleus_polygons_um',self.nucleus_polygons_um)):
            if outlines is None:
                continue
            if len(outlines) != len(points):
                raise ValueError('分割轮廓行数必须匹配质心。')
            validated = []
            for item in outlines:
                if item is not None:
                    item = item if isinstance(item, BaseGeometry) else Polygon(item)
                    if (item.geom_type not in ('Polygon','MultiPolygon') or item.is_empty or not item.is_valid
                            or item.has_z or not np.isfinite(get_coordinates(item)).all()):
                        raise ValueError('分割轮廓必须为有效二维微米多边形。')
                validated.append(item)
            object.__setattr__(self,name,tuple(validated))


class SegmentationProvider(Protocol):
    def segment(self, slide: SlideReader, roi: AnnotationRecord, channels: Sequence[str],
                *, cancel: Event) -> CellLayerOutput: ...


class PhenotypingProvider(Protocol):
    def phenotype(self, slide: SlideReader, roi: AnnotationRecord, channels: Sequence[str],
                  cells: CellLayerOutput, *, cancel: Event) -> CellLayerOutput: ...


class TilePostFilter(Protocol):
    def __call__(self, rgba: Pixels, /) -> Pixels:
        """Receive a composed uint8 RGB(A) tile and return the same shape/dtype."""
        ...


class BatchSlideJob(Protocol):
    def run(self, slide_path: Path, output_dir: Path, *, cancel: Event,
            progress: Callable[[int, str], None]) -> None: ...
