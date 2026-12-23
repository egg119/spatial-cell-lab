"""Interactive QuPath-aligned TMA core measurements table with lazy core thumbnails."""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import ceil, floor, isfinite
from os import PathLike, fspath
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any
from weakref import WeakSet

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPointF,
    QRectF,
    QSize,
    QSortFilterProxyModel,
    Qt,
    QTimer,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QStyledItemDelegate,
    QTableView,
    QVBoxLayout,
)
from shapely.geometry import Point

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.ui.wsi_view import image_for_pixels
from spatial_protein_app.wsi.extensions import AnnotationRecord
from spatial_protein_app.wsi.readers import SlideReader, open_slide
from spatial_protein_app.wsi.tiles import compose, initial_display
from spatial_protein_app.wsi.tma import MISS, VALID, TMACore, TMAGridPlan

THUMB_SIZE = 64
THUMB_ROW_HEIGHT = 72
COMPACT_ROW_HEIGHT = 28
MAX_THUMB_CACHE = 512
THUMB_BATCH_LIMIT = 24
MAX_THUMB_RETRIES = 1
TARGET_CORE_VIEWPORT_FRACTION = 0.55
CORE_CROP_SPAN_FACTOR = 1.15
SORT_ROLE = Qt.ItemDataRole.UserRole + 1

COL_THUMB = 0
COL_IMAGE = 1
COL_CORE_ID = 2
COL_MISSING = 3
COL_SAMPLE_LABEL = 4
COL_CENTROID_X = 5
COL_CENTROID_Y = 6
COL_DIAMETER = 7
COL_TISSUE_PCT = 8
COL_OBJECT_ID = 9

_CORE_ID_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
_ROOT_INDEX = QModelIndex()


@dataclass(frozen=True, slots=True)
class _ColumnDef:
    key: str
    title: str
    width: int
    numeric: bool = False


COLUMNS: tuple[_ColumnDef, ...] = (
    _ColumnDef("thumbnail", "Thumbnail", 84, False),
    _ColumnDef("image", "Image", 192, False),
    _ColumnDef("tma_core", "TMA Core", 88, False),
    _ColumnDef("missing_core", "Missing core", 98, False),
    _ColumnDef("sample_label", "Sample Label", 124, False),
    _ColumnDef("centroid_x_um", "Centroid X µm", 118, True),
    _ColumnDef("centroid_y_um", "Centroid Y µm", 118, True),
    _ColumnDef("diameter_mm", "Diameter mm", 108, True),
    _ColumnDef("tissue_pct", "Tissue %", 92, True),
    _ColumnDef("object_id", "Object ID", 272, False),
)


def _safe_close_reader(reader: SlideReader | None) -> None:
    if reader is None:
        return
    try:
        reader.close()
    except Exception:
        pass


class _PrivateReaderSlot:
    """Thread-safe owner of an isolated read-only SlideReader with async retirement."""

    def __init__(
        self,
        key: tuple[Any, ...],
        factory: Callable[[Path], SlideReader],
        path: Path,
        main_reader: SlideReader | None = None,
        is_protected_reader: Callable[[Any], bool] | None = None,
    ) -> None:
        self.key = key
        self._factory = factory
        self._path = path
        self._initial_main_reader: SlideReader | None = main_reader
        self._is_protected_reader: Callable[[Any], bool] | None = is_protected_reader
        self._state_lock = Lock()
        self._reader: SlideReader | None = None
        self._in_use: int = 0
        self._retired: bool = False
        self._closed: bool = False

    @staticmethod
    def _is_protected(
        candidate: SlideReader | None,
        initial_main_reader: SlideReader | None,
        is_protected_reader: Callable[[Any], bool] | None,
    ) -> bool:
        if candidate is None:
            return False
        if initial_main_reader is not None and candidate is initial_main_reader:
            return True
        if is_protected_reader is not None:
            try:
                return bool(is_protected_reader(candidate))
            except Exception:
                return False
        return False

    def acquire(self, cancel: Event) -> SlideReader | None:
        """Open lazily on a worker thread and hold a reference until release()."""
        with self._state_lock:
            if self._retired or cancel.is_set():
                return None
            self._in_use += 1
            reader = self._reader
            initial_main_reader = self._initial_main_reader
            is_protected_reader = self._is_protected_reader
        if reader is not None:
            if self._is_protected(reader, initial_main_reader, is_protected_reader):
                with self._state_lock:
                    self._in_use = max(0, self._in_use - 1)
                    if self._reader is reader:
                        self._reader = None
                    if self._retired and self._in_use == 0:
                        self._initial_main_reader = None
                        self._is_protected_reader = None
                raise RuntimeError("cached private slide reader matches protected main SlideReader")
            return reader
        try:
            opened = self._factory(self._path)
            if opened is None:
                raise RuntimeError("private slide reader factory returned None")
            if self._is_protected(opened, initial_main_reader, is_protected_reader):
                raise RuntimeError("private slide reader factory returned protected main SlideReader")
        except Exception:
            with self._state_lock:
                self._in_use = max(0, self._in_use - 1)
                if self._retired and self._in_use == 0:
                    self._initial_main_reader = None
                    self._is_protected_reader = None
            raise
        close_now = False
        existing: SlideReader | None = None
        with self._state_lock:
            if self._retired or cancel.is_set():
                self._in_use = max(0, self._in_use - 1)
                if self._retired and self._in_use == 0:
                    self._initial_main_reader = None
                    self._is_protected_reader = None
                close_now = True
            elif self._reader is not None:
                existing = self._reader
                close_now = True
            else:
                self._reader = opened
                existing = opened
        if close_now:
            if not self._is_protected(opened, initial_main_reader, is_protected_reader):
                _safe_close_reader(opened)
            return existing
        return opened

    def release(self) -> None:
        """Release worker reference and close the private reader if already retired."""
        to_close: SlideReader | None = None
        initial_main_reader: SlideReader | None = None
        is_protected_reader: Callable[[Any], bool] | None = None
        with self._state_lock:
            self._in_use = max(0, self._in_use - 1)
            if self._retired and self._in_use == 0:
                initial_main_reader = self._initial_main_reader
                is_protected_reader = self._is_protected_reader
                self._initial_main_reader = None
                self._is_protected_reader = None
                if not self._closed and self._reader is not None:
                    to_close = self._reader
                    self._reader = None
                    self._closed = True
        if to_close is not None and not self._is_protected(to_close, initial_main_reader, is_protected_reader):
            _safe_close_reader(to_close)

    def retire_async(self) -> None:
        """Mark retired without ever blocking GUI thread on native I/O or reader lock."""
        to_close: SlideReader | None = None
        initial_main_reader: SlideReader | None = None
        is_protected_reader: Callable[[Any], bool] | None = None
        with self._state_lock:
            if self._retired:
                return
            self._retired = True
            if self._in_use == 0:
                initial_main_reader = self._initial_main_reader
                is_protected_reader = self._is_protected_reader
                self._initial_main_reader = None
                self._is_protected_reader = None
                if not self._closed and self._reader is not None:
                    to_close = self._reader
                    self._reader = None
                    self._closed = True
        if to_close is not None and not self._is_protected(to_close, initial_main_reader, is_protected_reader):
            Thread(target=_safe_close_reader, args=(to_close,), name="wsi-tma-thumb-reader-close", daemon=True).start()


def match_core_annotation_id(core: TMACore, records_by_name: Mapping[str, AnnotationRecord]) -> str:
    """Match published TMA annotation ID using exact wsi/tma.py export_tma_summary_csv geometry rules."""
    radius = core.diameter_um / 2.0
    record = records_by_name.get(core.core_id)
    if record is not None and (
        math.dist(record.geometry.centroid.coords[0], core.center_um) > 0.01
        or abs(record.geometry.bounds[2] - record.geometry.bounds[0] - core.diameter_um) > 0.01
    ):
        disk = Point(core.center_um).buffer(radius, quad_segs=48)
        clipped = disk.intersection(record.geometry.envelope)
        if (
            record.annotation_kind != "tma_core"
            or not clipped.area
            or clipped.symmetric_difference(record.geometry).area > 0.01 * radius
        ):
            record = None
    return record.annotation_id if record is not None else ""


def match_tma_annotation_ids(
    cores: Iterable[TMACore], annotations: Iterable[AnnotationRecord] = ()
) -> tuple[str, ...]:
    records = {r.name: r for r in annotations if r.role == "TMA"}
    return tuple(match_core_annotation_id(core, records) for core in cores)


def _core_thumb_key(core: TMACore) -> tuple[int, int, float, float, float, bool]:
    return (
        core.row,
        core.col,
        round(float(core.center_um[0]), 3),
        round(float(core.center_um[1]), 3),
        round(float(core.diameter_um), 3),
        bool(core.missing),
    )


def _core_id_sort_key(core_id: str) -> tuple[int, str, int, str]:
    match = _CORE_ID_RE.match(core_id.strip())
    if match:
        letters, digits = match.groups()
        return (0, letters.upper(), int(digits), core_id)
    return (1, core_id.casefold(), 0, core_id)


def _format_diameter_mm(diameter_um: float) -> str:
    val = diameter_um / 1000.0
    if not isfinite(val):
        return ""
    text = f"{val:.3f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


def _select_pyramid_level(scales: tuple[tuple[float, float], ...], diameter_px_level0: float) -> int:
    """Choose the coarsest pyramid level where core diameter lands in ~64–256 px."""
    if not scales:
        return 0
    diameters = [diameter_px_level0 / max(float(sx), float(sy), 1e-9) for sx, sy in scales]
    in_band = [idx for idx, d in enumerate(diameters) if 64.0 <= d <= 256.0]
    if in_band:
        return min(in_band, key=lambda idx: diameters[idx])
    above_min = [idx for idx, d in enumerate(diameters) if d >= 64.0]
    if above_min:
        return min(above_min, key=lambda idx: diameters[idx])
    return max(range(len(diameters)), key=lambda idx: diameters[idx])


def _render_core_thumbnail_pixmap(
    qimg: QImage | None,
    box_x0: float,
    box_y0: float,
    span_um: float,
    img_rect_um: tuple[float, float, float, float],
    diameter_um: float,
    missing: bool,
) -> QPixmap:
    pix = QPixmap(THUMB_SIZE, THUMB_SIZE)
    pix.fill(QColor("#131820"))
    inner_margin = 1.0
    inner_size = THUMB_SIZE - 2.0 * inner_margin
    inner_rect = QRectF(inner_margin, inner_margin, inner_size, inner_size)
    with QPainter(pix) as painter:
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if qimg is not None and not qimg.isNull() and span_um > 0:
            ix0, iy0, iw, ih = img_rect_um
            scale = inner_size / span_um
            painter.save()
            painter.setClipRect(inner_rect)
            dest = QRectF(
                inner_margin + (ix0 - box_x0) * scale,
                inner_margin + (iy0 - box_y0) * scale,
                iw * scale,
                ih * scale,
            )
            painter.drawImage(dest, qimg, QRectF(qimg.rect()))
            painter.restore()
        # Crisp circular core contour ring
        radius_px = (diameter_um / max(span_um, 1e-6)) * inner_size * 0.5
        radius_px = max(6.0, min(inner_size * 0.5 - 2.0, radius_px))
        ring_color = QColor(MISS if missing else VALID)
        ring_pen = QPen(ring_color, 2.0, Qt.PenStyle.DashLine if missing else Qt.PenStyle.SolidLine)
        painter.setPen(ring_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        center = QPointF(THUMB_SIZE * 0.5, THUMB_SIZE * 0.5)
        painter.drawEllipse(center, radius_px, radius_px)
        # Subtle high-contrast square frame so brightfield/darkfield cores read cleanly in dark UI
        painter.setPen(QPen(QColor("#435064"), 1.0))
        painter.drawRect(QRectF(0.5, 0.5, THUMB_SIZE - 1.0, THUMB_SIZE - 1.0))
    return pix


class _TMAThumbnailDelegate(QStyledItemDelegate):
    """Paints cached 64×64 circular TMA core thumbnails centered in column 0."""

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        self.initStyleOption(option, index)
        painter.save()
        try:
            style = option.widget.style() if option.widget is not None else QApplication.style()
            style.drawPrimitive(style.PrimitiveElement.PE_PanelItemViewItem, option, painter, option.widget)
            pix = index.data(Qt.ItemDataRole.DecorationRole)
            rect = option.rect
            x = rect.x() + (rect.width() - THUMB_SIZE) // 2
            y = rect.y() + (rect.height() - THUMB_SIZE) // 2
            target = QRectF(x, y, THUMB_SIZE, THUMB_SIZE)
            if isinstance(pix, QPixmap) and not pix.isNull():
                painter.drawPixmap(target, pix, QRectF(pix.rect()))
            else:
                painter.fillRect(target, QColor("#131820"))
                painter.setPen(QPen(QColor("#384354"), 1.0))
                painter.drawRect(target.adjusted(0.5, 0.5, -0.5, -0.5))
        finally:
            painter.restore()

    def sizeHint(self, option, index: QModelIndex) -> QSize:
        return QSize(THUMB_SIZE + 16, THUMB_ROW_HEIGHT)


class TMAMeasurementsModel(QAbstractTableModel):
    """Table model exposing TMA core measurements and lazy thumbnails."""

    def __init__(self, owner: TMAMeasurementsDialog) -> None:
        super().__init__(owner)
        self._owner = owner
        self._cores: tuple[TMACore, ...] = ()
        self._object_ids: tuple[str, ...] = ()
        self._slide_name: str = ""

    @property
    def cores(self) -> tuple[TMACore, ...]:
        return self._cores

    def core_at(self, row: int) -> TMACore | None:
        if 0 <= row < len(self._cores):
            return self._cores[row]
        return None

    def object_id_at(self, row: int) -> str:
        if 0 <= row < len(self._object_ids):
            return self._object_ids[row]
        return ""

    def set_cores(self, cores: tuple[TMACore, ...], object_ids: tuple[str, ...], slide_name: str) -> None:
        if len(cores) == len(self._cores) and len(cores) > 0:
            self._cores = cores
            self._object_ids = object_ids
            self._slide_name = slide_name
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(cores) - 1, len(COLUMNS) - 1),
            )
            return
        self.beginResetModel()
        self._cores = cores
        self._object_ids = object_ids
        self._slide_name = slide_name
        self.endResetModel()

    def clear(self) -> None:
        if not self._cores:
            self._object_ids = ()
            self._slide_name = ""
            return
        self.beginResetModel()
        self._cores = ()
        self._object_ids = ()
        self._slide_name = ""
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = _ROOT_INDEX) -> int:
        return 0 if parent.isValid() else len(self._cores)

    def columnCount(self, parent: QModelIndex = _ROOT_INDEX) -> int:
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(COLUMNS):
                return COLUMNS[section].title
            return None
        return str(section + 1)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        row, col = index.row(), index.column()
        if not (0 <= row < len(self._cores) and 0 <= col < len(COLUMNS)):
            return None
        core = self._cores[row]
        if col == COL_THUMB:
            if role == Qt.ItemDataRole.DecorationRole:
                return self._owner.get_cached_thumbnail(row)
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return self._display_value(row, col, core)
        if role == SORT_ROLE:
            return self._sort_value(row, col, core)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if COLUMNS[col].numeric:
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if col in (COL_CORE_ID, COL_MISSING):
                return int(Qt.AlignmentFlag.AlignCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ForegroundRole:
            if col == COL_MISSING:
                return QColor(MISS if core.missing else VALID)
        return None

    def _display_value(self, row: int, col: int, core: TMACore) -> str:
        if col == COL_IMAGE:
            return self._slide_name
        if col == COL_CORE_ID:
            return core.core_id
        if col == COL_MISSING:
            return "true" if core.missing else "false"
        if col == COL_SAMPLE_LABEL:
            return core.sample_label
        if col == COL_CENTROID_X:
            return f"{core.center_um[0]:.1f}"
        if col == COL_CENTROID_Y:
            return f"{core.center_um[1]:.1f}"
        if col == COL_DIAMETER:
            return _format_diameter_mm(core.diameter_um)
        if col == COL_TISSUE_PCT:
            return f"{core.tissue_fraction * 100.0:.1f}"
        if col == COL_OBJECT_ID:
            return self._object_ids[row] if row < len(self._object_ids) else ""
        return ""

    def _sort_value(self, row: int, col: int, core: TMACore) -> Any:
        if col == COL_IMAGE:
            return self._slide_name.casefold()
        if col == COL_CORE_ID:
            return _core_id_sort_key(core.core_id)
        if col == COL_MISSING:
            return 1 if core.missing else 0
        if col == COL_SAMPLE_LABEL:
            return core.sample_label.casefold()
        if col == COL_CENTROID_X:
            return float(core.center_um[0])
        if col == COL_CENTROID_Y:
            return float(core.center_um[1])
        if col == COL_DIAMETER:
            return float(core.diameter_um / 1000.0)
        if col == COL_TISSUE_PCT:
            return float(core.tissue_fraction * 100.0)
        if col == COL_OBJECT_ID:
            return (self._object_ids[row] if row < len(self._object_ids) else "").casefold()
        return ""

    def notify_thumbnails_updated(self, rows: list[int]) -> None:
        if not rows or not self._cores:
            return
        top = min(rows)
        bottom = max(rows)
        if 0 <= top <= bottom < len(self._cores):
            self.dataChanged.emit(
                self.index(top, COL_THUMB),
                self.index(bottom, COL_THUMB),
                [Qt.ItemDataRole.DecorationRole],
            )


class _TMAFilterProxyModel(QSortFilterProxyModel):
    """Handles missing-core row filtering and type-aware / natural column sorting."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._hide_missing: bool = False
        self.setSortRole(SORT_ROLE)
        self.setDynamicSortFilter(True)

    @property
    def hide_missing(self) -> bool:
        return self._hide_missing

    def set_hide_missing(self, hide: bool) -> None:
        hide = bool(hide)
        if self._hide_missing == hide:
            return
        if hasattr(self, "beginFilterChange") and hasattr(self, "endFilterChange"):
            self.beginFilterChange()
            self._hide_missing = hide
            self.endFilterChange(QSortFilterProxyModel.Direction.Rows)
        else:
            self._hide_missing = hide
            self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        if not self._hide_missing:
            return True
        model = self.sourceModel()
        if not isinstance(model, TMAMeasurementsModel):
            return True
        core = model.core_at(source_row)
        return core is not None and not core.missing

    def lessThan(self, source_left: QModelIndex, source_right: QModelIndex) -> bool:
        left = self.sourceModel().data(source_left, SORT_ROLE)
        right = self.sourceModel().data(source_right, SORT_ROLE)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            l_nan = isinstance(left, float) and not isfinite(left)
            r_nan = isinstance(right, float) and not isfinite(right)
            if l_nan or r_nan:
                return not l_nan and r_nan
            return left < right
        if isinstance(left, tuple) and isinstance(right, tuple):
            return left < right
        return str(left or "") < str(right or "")


class TMAMeasurementsDialog(QDialog):
    """Interactive TMA core measurements table aligned with QuPath's TMA measurements view."""

    def __init__(
        self,
        main,
        plan: TMAGridPlan | None = None,
        *,
        annotations: Iterable[AnnotationRecord] = (),
        slide_name: str = "",
        save_csv_callback: Callable[[], None] | None = None,
        reader_factory: Callable[[Path], SlideReader] | None = None,
    ) -> None:
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.reader_factory: Callable[[Path], SlideReader] | None = reader_factory
        self._save_csv_callback = save_csv_callback
        self._plan: TMAGridPlan | None = None
        self._slide_name: str = slide_name
        self._slide_token: Any = None
        self._generation: int = 0
        self._closed: bool = False
        self._thumb_cache: OrderedDict[tuple[Any, ...], QPixmap] = OrderedDict()
        self._thumb_inflight: set[tuple[Any, ...]] = set()
        self._thumb_fail_counts: dict[tuple[Any, ...], int] = {}
        self._thumb_failed_permanently: set[tuple[Any, ...]] = set()
        self._open_fail_count: int = 0
        self._open_circuit_broken: bool = False
        self._placeholder_pixmaps: dict[bool, QPixmap] = {}
        self._protected_readers_lock = Lock()
        self._protected_main_readers: WeakSet[Any] = WeakSet()
        self._fallback_protected_reader: Any = None
        self._record_protected_main_reader()
        self._private_reader_slot: _PrivateReaderSlot | None = None
        self._thumb_task: CancellableTask | None = None
        self._rendered_count: int = 0

        self.setWindowTitle("TMA 芯位测量表")
        self.resize(1380, 700)
        self.setMinimumSize(820, 440)
        self.setStyleSheet(
            "QDialog {background:#1E222A;color:#ECEFF4;}"
            "QLabel, QCheckBox {color:#DFE5EE;}"
            "QCheckBox::indicator {width:15px;height:15px;border:1px solid #637286;border-radius:3px;background:#15181E;}"
            "QCheckBox::indicator:checked {background:#365E8D;border-color:#74ACFA;}"
            "QPushButton {background:#303744;color:#EEF2F7;border:1px solid #4A5568;border-radius:4px;padding:5px 10px;}"
            "QPushButton:hover {background:#3E4859;}"
            "QPushButton:checked {background:#365E8D;border-color:#74ACFA;color:#FFFFFF;}"
            "QPushButton:disabled {color:#7E8796;background:#262B34;}"
            "QLineEdit {background:#15181E;color:#EEF2F7;border:1px solid #4A5568;border-radius:4px;padding:4px 8px;}"
            "QTableView {background:#161920;alternate-background-color:#1D222B;color:#ECEFF4;"
            "gridline-color:#323A47;border:1px solid #434E5E;selection-background-color:#355B89;selection-color:#FFFFFF;}"
            "QTableView::item {padding:0px 8px;}"
            "QTableView QTableCornerButton::section {background:#252B35;border:1px solid #434E5E;}"
            "QHeaderView::section {background:#252B35;color:#ECEFF4;border:1px solid #434E5E;padding:5px 8px;font-weight:600;}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Top toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self.save_csv_btn = QPushButton("保存 CSV...", self)
        self.save_csv_btn.setToolTip("导出 TMA 芯位汇总 CSV（与 TMA 面板导出格式完全一致）")

        self.copy_btn = QPushButton("复制选中行", self)
        self.copy_btn.setToolTip("以制表符分隔格式复制当前选中的芯位行到剪贴板")

        self.show_thumbs_btn = QPushButton("显示缩略图", self)
        self.show_thumbs_btn.setCheckable(True)
        self.show_thumbs_btn.setChecked(True)
        self.show_thumbs_btn.setToolTip("切换显示或隐藏圆形芯位缩略图列")

        self.show_ids_btn = QPushButton("显示 Object ID", self)
        self.show_ids_btn.setCheckable(True)
        self.show_ids_btn.setChecked(True)
        self.show_ids_btn.setToolTip("切换显示或隐藏已发布 TMA 标注的 Object ID 列")

        self.status_label = QLabel("双击任意芯位行可在主切片画布中居中定位。", self)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setStyleSheet("color:#A8B4C4;padding-left:6px;")

        for widget in (self.save_csv_btn, self.copy_btn, self.show_thumbs_btn, self.show_ids_btn):
            toolbar.addWidget(widget)
        toolbar.addWidget(self.status_label, 1)
        root.addLayout(toolbar)

        # Table view with sort/filter proxy
        self.source_model = TMAMeasurementsModel(self)
        self.proxy_model = _TMAFilterProxyModel(self)
        self.proxy_model.setSourceModel(self.source_model)
        self.table = QTableView(self)
        self.table.setModel(self.proxy_model)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(-1, Qt.SortOrder.AscendingOrder)
        self.table.setWordWrap(False)
        self.table.setShowGrid(True)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.verticalHeader().setDefaultSectionSize(THUMB_ROW_HEIGHT)
        self.table.verticalHeader().setMinimumWidth(42)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.horizontalHeader().setSortIndicatorShown(True)
        self._thumb_delegate = _TMAThumbnailDelegate(self.table)
        self.table.setItemDelegateForColumn(COL_THUMB, self._thumb_delegate)
        for idx, col_def in enumerate(COLUMNS):
            self.table.setColumnWidth(idx, col_def.width)
        root.addWidget(self.table, 1)

        # Bottom QuPath-aligned bar: Column filter + Hide missing cores + real-time count
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        filter_label = QLabel("列过滤：", self)
        self.column_filter = QLineEdit(self)
        self.column_filter.setPlaceholderText("列过滤...")
        self.column_filter.setClearButtonEnabled(True)
        self.hide_missing_check = QCheckBox("隐藏缺失芯", self)
        self.hide_missing_check.setChecked(False)
        self.count_label = QLabel("有效 0 / 共 0 芯", self)
        self.count_label.setTextFormat(Qt.TextFormat.PlainText)
        self.count_label.setStyleSheet("font-weight:600;color:#DCE6F2;padding-left:6px;")
        bottom.addWidget(filter_label)
        bottom.addWidget(self.column_filter, 1)
        bottom.addWidget(self.hide_missing_check)
        bottom.addWidget(self.count_label)
        root.addLayout(bottom)

        # Debounced viewport thumbnail timer (unique parent ownership)
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(25)
        self._thumb_timer.timeout.connect(self._request_visible_thumbnails)

        # Signals
        self.save_csv_btn.clicked.connect(self.save_csv)
        self.copy_btn.clicked.connect(self.copy_selected_rows)
        self.show_thumbs_btn.toggled.connect(self._on_toggle_thumbs)
        self.show_ids_btn.toggled.connect(self._apply_column_visibility)
        self.column_filter.textChanged.connect(self._apply_column_visibility)
        self.hide_missing_check.toggled.connect(self._on_hide_missing_toggled)
        self.table.doubleClicked.connect(self._on_double_clicked)
        self.table.verticalScrollBar().valueChanged.connect(self._schedule_thumbnails)
        self.table.horizontalHeader().sortIndicatorChanged.connect(self._schedule_thumbnails)

        install_wheel_guard(self)

        if plan is not None:
            self.set_plan(plan, annotations=annotations, slide_name=slide_name)

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def thumb_cache(self) -> OrderedDict[tuple[Any, ...], QPixmap]:
        return self._thumb_cache

    @property
    def rendered_thumbnail_count(self) -> int:
        return self._rendered_count

    @property
    def failed_thumbnail_keys(self) -> frozenset[tuple[Any, ...]]:
        return frozenset(self._thumb_failed_permanently)

    @property
    def open_circuit_broken(self) -> bool:
        return self._open_circuit_broken

    @property
    def failed_thumbnail_rows(self) -> frozenset[int]:
        if self._plan is None:
            return frozenset()
        return frozenset(
            row
            for row, core in enumerate(self._plan.cores)
            if _core_thumb_key(core) in self._thumb_failed_permanently
        )

    def _placeholder_thumbnail(self, missing: bool) -> QPixmap:
        pix = self._placeholder_pixmaps.get(missing)
        if pix is None or pix.isNull():
            pix = QPixmap(THUMB_SIZE, THUMB_SIZE)
            pix.fill(QColor("#161B24"))
            with QPainter(pix) as painter:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(QPen(QColor("#475264"), 1.0))
                painter.drawRect(QRectF(0.5, 0.5, THUMB_SIZE - 1.0, THUMB_SIZE - 1.0))
                painter.setPen(QPen(QColor("#5C687A"), 1.5))
                margin = 20.0
                painter.drawLine(QPointF(margin, margin), QPointF(THUMB_SIZE - margin, THUMB_SIZE - margin))
                painter.drawLine(QPointF(THUMB_SIZE - margin, margin), QPointF(margin, THUMB_SIZE - margin))
                ring_color = QColor(MISS if missing else VALID)
                ring_pen = QPen(ring_color, 1.8, Qt.PenStyle.DashLine if missing else Qt.PenStyle.SolidLine)
                painter.setPen(ring_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                radius = (THUMB_SIZE - 10.0) * 0.5
                painter.drawEllipse(QPointF(THUMB_SIZE * 0.5, THUMB_SIZE * 0.5), radius, radius)
            self._placeholder_pixmaps[missing] = pix
        return pix

    def get_cached_thumbnail(self, source_row: int) -> QPixmap | None:
        core = self.source_model.core_at(source_row)
        if core is None:
            return None
        key = _core_thumb_key(core)
        pix = self._thumb_cache.get(key)
        if pix is not None:
            self._thumb_cache.move_to_end(key)
            return pix
        if self._open_circuit_broken or key in self._thumb_failed_permanently:
            return self._placeholder_thumbnail(core.missing)
        return None

    def _put_cached_thumbnail(self, key: tuple[Any, ...], pix: QPixmap) -> None:
        if key in self._thumb_cache:
            self._thumb_cache.move_to_end(key)
            self._thumb_cache[key] = pix
            return
        while len(self._thumb_cache) >= MAX_THUMB_CACHE:
            self._thumb_cache.popitem(last=False)
        self._thumb_cache[key] = pix

    def _thumbnails_active(self) -> bool:
        return (
            not self._closed
            and not self._open_circuit_broken
            and self._plan is not None
            and self.isVisible()
            and self.show_thumbs_btn.isChecked()
            and not self.table.isColumnHidden(COL_THUMB)
            and self.main.reader is not None
            and self.main.view.coordinates.calibrated
        )

    def set_plan(
        self,
        plan: TMAGridPlan,
        *,
        annotations: Iterable[AnnotationRecord] = (),
        slide_name: str = "",
    ) -> None:
        self._record_protected_main_reader()
        current_token = getattr(self.main, "slide_token", None)
        slide_changed = self._slide_token is not None and self._slide_token != current_token
        old_keys = {_core_thumb_key(c) for c in self._plan.cores} if self._plan is not None else set()
        new_keys = {_core_thumb_key(c) for c in plan.cores}
        thumbs_changed = slide_changed or (new_keys != old_keys)

        if slide_changed:
            self.cancel_thumbnails()
            self._thumb_cache.clear()
            self._rendered_count = 0
        elif thumbs_changed:
            # Incremental update: keep still-valid thumbnails, only drop changed/removed cores.
            for stale_key in [k for k in self._thumb_cache if k not in new_keys]:
                self._thumb_cache.pop(stale_key, None)
            if self._thumb_task is not None:
                self.cancel_thumbnails(retire_reader=False)
            else:
                self._thumb_timer.stop()
                self._thumb_inflight.clear()
                for stale_key in [k for k in self._thumb_fail_counts if k not in new_keys]:
                    self._thumb_fail_counts.pop(stale_key, None)
                self._thumb_failed_permanently.intersection_update(new_keys)

        self._plan = plan
        self._slide_token = current_token
        image_name = slide_name or (self.main.reader.path.name if self.main.reader is not None else self._slide_name)
        self._slide_name = image_name
        object_ids = match_tma_annotation_ids(plan.cores, annotations)
        self.source_model.set_cores(plan.cores, object_ids, image_name)
        title = f"TMA 芯位测量表 - {image_name}" if image_name else "TMA 芯位测量表"
        self.setWindowTitle(title)
        self._apply_column_visibility()
        self._update_count_label()
        has_rows = len(plan.cores) > 0
        self.save_csv_btn.setEnabled(has_rows and self._save_csv_callback is not None)
        self.copy_btn.setEnabled(has_rows)
        if thumbs_changed and self._thumbnails_active():
            self._schedule_thumbnails()
        elif self._thumbnails_active() and self._has_missing_visible_thumbnails():
            self._schedule_thumbnails()

    def clear_plan(self) -> None:
        self._record_protected_main_reader()
        self.cancel_thumbnails(retire_reader=True)
        self._thumb_cache.clear()
        self._rendered_count = 0
        self._plan = None
        self._slide_token = None
        self.source_model.clear()
        self._update_count_label()
        self.save_csv_btn.setEnabled(False)
        self.copy_btn.setEnabled(False)
        self.status_label.setText("暂无 TMA 芯位数据。")

    def invalidate_thumbnails(self) -> None:
        self.cancel_thumbnails(retire_reader=True)
        self._thumb_cache.clear()
        self._rendered_count = 0
        if self.source_model.rowCount() > 0:
            self.source_model.notify_thumbnails_updated([0, self.source_model.rowCount() - 1])
            if self._thumbnails_active():
                self._schedule_thumbnails()

    def _record_protected_main_reader(self, reader: Any = None) -> None:
        try:
            current = getattr(self.main, "reader", None)
        except Exception:
            current = None
        candidates = (
            (reader, current)
            if reader is not None and reader is not current
            else (reader if reader is not None else current,)
        )
        with self._protected_readers_lock:
            for target in candidates:
                if target is None:
                    continue
                try:
                    self._protected_main_readers.add(target)
                except TypeError:
                    self._fallback_protected_reader = target

    def _is_protected_main_reader(self, candidate: Any) -> bool:
        if candidate is None:
            return False
        try:
            if getattr(self.main, "reader", None) is candidate:
                self._record_protected_main_reader(candidate)
                return True
        except Exception:
            pass
        with self._protected_readers_lock:
            if self._fallback_protected_reader is candidate:
                return True
            if any(protected is candidate for protected in tuple(self._protected_main_readers)):
                return True
        return False

    def _retire_private_reader(self) -> None:
        slot = self._private_reader_slot
        self._private_reader_slot = None
        if slot is not None:
            slot.retire_async()

    def _private_reader_slot_for(self, main_reader: SlideReader) -> _PrivateReaderSlot | None:
        """Build or reuse an isolated reader slot without ever probing the filesystem on GUI thread."""
        self._record_protected_main_reader(main_reader)
        factory = self.reader_factory or open_slide
        raw_path = getattr(main_reader, "path", None)
        if isinstance(raw_path, Path):
            slide_path = raw_path
        elif isinstance(raw_path, (str, PathLike)):
            path_text = fspath(raw_path)
            if not isinstance(path_text, str) or not path_text.strip():
                self._retire_private_reader()
                return None
            slide_path = Path(path_text)
        else:
            self._retire_private_reader()
            return None
        key = (getattr(self.main, "slide_token", None), slide_path, id(factory), id(main_reader))
        slot = self._private_reader_slot
        if slot is not None and slot.key == key:
            return slot
        self._retire_private_reader()
        slot = _PrivateReaderSlot(
            key,
            factory,
            slide_path,
            main_reader=main_reader,
            is_protected_reader=self._is_protected_main_reader,
        )
        self._private_reader_slot = slot
        return slot

    def cancel_thumbnails(self, *, retire_reader: bool = True) -> None:
        self._record_protected_main_reader()
        self._generation += 1
        self._open_fail_count = 0
        self._open_circuit_broken = False
        self._thumb_timer.stop()
        retire_task(self._thumb_task)
        self._thumb_task = None
        self._thumb_inflight.clear()
        self._thumb_fail_counts.clear()
        self._thumb_failed_permanently.clear()
        if retire_reader:
            self._retire_private_reader()

    def _record_open_failure(
        self, failed_items: list[tuple[int, tuple[Any, ...], bool]], generation: int
    ) -> None:
        if self._closed or generation != self._generation or self._plan is None:
            return
        self._open_fail_count += 1
        if self._open_fail_count > MAX_THUMB_RETRIES:
            self._open_circuit_broken = True
            for _source_row, key, missing in failed_items:
                self._thumb_failed_permanently.add(key)
                self._put_cached_thumbnail(key, self._placeholder_thumbnail(missing))
            row_count = self.source_model.rowCount()
            if row_count > 0:
                self.source_model.notify_thumbnails_updated([0, row_count - 1])

    def _record_thumbnail_failures(
        self, failed_items: list[tuple[int, tuple[Any, ...], bool]], generation: int
    ) -> None:
        if self._closed or generation != self._generation or self._plan is None:
            return
        updated_rows: list[int] = []
        for source_row, key, missing in failed_items:
            if key in self._thumb_failed_permanently:
                continue
            attempts = self._thumb_fail_counts.get(key, 0) + 1
            self._thumb_fail_counts[key] = attempts
            if attempts > MAX_THUMB_RETRIES:
                self._thumb_failed_permanently.add(key)
                self._put_cached_thumbnail(key, self._placeholder_thumbnail(missing))
                updated_rows.append(source_row)
        if updated_rows:
            self.source_model.notify_thumbnails_updated(updated_rows)

    def _on_toggle_thumbs(self, checked: bool) -> None:
        self._apply_column_visibility()
        if not checked:
            self.cancel_thumbnails(retire_reader=True)
        elif self._thumbnails_active():
            self._schedule_thumbnails()

    def _on_hide_missing_toggled(self, checked: bool) -> None:
        self.proxy_model.set_hide_missing(checked)
        self._update_count_label()
        if self._thumbnails_active():
            self._schedule_thumbnails()

    def _apply_column_visibility(self, *_args) -> None:
        keyword = self.column_filter.text().strip().casefold()
        show_thumbs = self.show_thumbs_btn.isChecked()
        show_ids = self.show_ids_btn.isChecked()
        thumb_visible = False
        for idx, col_def in enumerate(COLUMNS):
            matches = (not keyword) or (keyword in col_def.title.casefold())
            if idx == COL_THUMB:
                visible = show_thumbs and matches
                thumb_visible = visible
            elif idx == COL_OBJECT_ID:
                visible = show_ids and matches
            else:
                visible = matches
            self.table.setColumnHidden(idx, not visible)

        self.table.verticalHeader().setDefaultSectionSize(THUMB_ROW_HEIGHT if thumb_visible else COMPACT_ROW_HEIGHT)
        if not thumb_visible:
            self.cancel_thumbnails(retire_reader=not show_thumbs)
        elif self._thumbnails_active() and self._has_missing_visible_thumbnails():
            self._schedule_thumbnails()

    def _update_count_label(self) -> None:
        cores = self.source_model.cores
        total = len(cores)
        valid = sum(1 for c in cores if not c.missing)
        visible = self.proxy_model.rowCount()
        if self.hide_missing_check.isChecked() or visible != total:
            self.count_label.setText(f"有效 {valid} / 共 {total} 芯（当前显示 {visible}）")
        else:
            self.count_label.setText(f"有效 {valid} / 共 {total} 芯")

    def visible_source_rows(self) -> list[int]:
        count = self.proxy_model.rowCount()
        if count <= 0:
            return []
        vp_h = max(1, self.table.viewport().height())
        row_h = max(1, self.table.verticalHeader().defaultSectionSize())
        top = self.table.rowAt(0)
        if top < 0:
            top = max(0, self.table.verticalScrollBar().value() // row_h)
        bottom = self.table.rowAt(vp_h - 1)
        if bottom < 0:
            bottom = min(count - 1, top + ceil(vp_h / row_h))
        start = max(0, top - 2)
        end = min(count - 1, bottom + 3)
        source_rows: list[int] = []
        for p_row in range(start, end + 1):
            src_idx = self.proxy_model.mapToSource(self.proxy_model.index(p_row, 0))
            if src_idx.isValid():
                source_rows.append(src_idx.row())
        return source_rows

    def _has_missing_visible_thumbnails(self) -> bool:
        if self._open_circuit_broken:
            return False
        for row in self.visible_source_rows():
            core = self.source_model.core_at(row)
            if core is None:
                continue
            key = _core_thumb_key(core)
            if (
                key not in self._thumb_cache
                and key not in self._thumb_inflight
                and key not in self._thumb_failed_permanently
            ):
                return True
        return False

    def _schedule_thumbnails(self, *_args) -> None:
        if not self._thumbnails_active():
            return
        self._thumb_timer.start()

    def _request_visible_thumbnails(self) -> None:
        if not self._thumbnails_active() or self._thumb_task is not None:
            return
        pending: list[tuple[int, tuple[Any, ...], TMACore]] = []
        for row in self.visible_source_rows():
            core = self.source_model.core_at(row)
            if core is None:
                continue
            key = _core_thumb_key(core)
            if (
                key not in self._thumb_cache
                and key not in self._thumb_inflight
                and key not in self._thumb_failed_permanently
            ):
                pending.append((row, key, core))
                if len(pending) >= THUMB_BATCH_LIMIT:
                    break
        if not pending:
            return

        main_reader = self.main.reader
        info = main_reader.info
        coords = self.main.view.coordinates
        lut = tuple(self.main.lut)
        if not lut or (not info.composite and len(lut) != len(info.channels)):
            lut = initial_display(main_reader)
        gray_index = self.main.gray_index
        miniswhite = getattr(main_reader, "miniswhite", False)
        reader_slot = self._private_reader_slot_for(main_reader)
        generation = self._generation

        for _row, key, _core in pending:
            self._thumb_inflight.add(key)

        def work(cancel: Event, _progress):
            rendered: list[
                tuple[
                    int,
                    tuple[Any, ...],
                    QImage | None,
                    tuple[float, float, float],
                    tuple[float, float, float, float],
                    float,
                    bool,
                ]
            ] = []
            failed: list[tuple[int, tuple[Any, ...], bool]] = []
            if cancel.is_set() or generation != self._generation:
                return rendered, failed, False
            if reader_slot is None:
                return rendered, [(r, k, c.missing) for r, k, c in pending], True
            try:
                active_reader = reader_slot.acquire(cancel)
            except Exception:
                if cancel.is_set() or generation != self._generation:
                    return rendered, failed, False
                return rendered, [(r, k, c.missing) for r, k, c in pending], True
            if active_reader is None:
                if cancel.is_set() or generation != self._generation:
                    return rendered, failed, False
                return rendered, [(r, k, c.missing) for r, k, c in pending], True

            try:
                active_info = active_reader.info
                active_miniswhite = getattr(active_reader, "miniswhite", miniswhite)
                active_lut = lut
                if not active_lut or (not active_info.composite and len(active_lut) != len(active_info.channels)):
                    active_lut = initial_display(active_reader)
                for source_row, key, core in pending:
                    if cancel.is_set() or generation != self._generation:
                        break
                    cx, cy = core.center_um
                    diameter_um = max(1.0, float(core.diameter_um))
                    span_um = CORE_CROP_SPAN_FACTOR * diameter_um
                    half_um = span_um * 0.5
                    box_x0, box_y0 = cx - half_um, cy - half_um
                    px0, py0 = coords.um_to_pixel(box_x0, box_y0)
                    px1, py1 = coords.um_to_pixel(box_x0 + span_um, box_y0 + span_um)
                    diam_px0 = max(
                        diameter_um / max(coords.x_um, 1e-9),
                        diameter_um / max(coords.y_um, 1e-9),
                        1.0,
                    )
                    level = _select_pyramid_level(active_info.scales, diam_px0)
                    sx, sy = active_info.scales[level]
                    lw, lh = active_info.sizes[level]
                    rx0 = max(0, floor(min(px0, px1) / sx))
                    ry0 = max(0, floor(min(py0, py1) / sy))
                    rx1 = min(lw, ceil(max(px0, px1) / sx))
                    ry1 = min(lh, ceil(max(py0, py1) / sy))
                    qimg = None
                    img_rect_um = (box_x0, box_y0, span_um, span_um)
                    if rx1 > rx0 and ry1 > ry0:
                        try:
                            raw = active_reader.read_region(level, rx0, ry0, rx1 - rx0, ry1 - ry0)
                            rgb = compose(raw, active_info, active_lut, active_miniswhite, gray_index)
                            qimg = image_for_pixels(rgb)
                        except Exception:
                            if cancel.is_set() or generation != self._generation:
                                break
                            failed.append((source_row, key, core.missing))
                            continue
                        ix0, iy0 = coords.pixel_to_um(rx0 * sx, ry0 * sy)
                        ix1, iy1 = coords.pixel_to_um(rx1 * sx, ry1 * sy)
                        img_rect_um = (ix0, iy0, max(ix1 - ix0, 1e-6), max(iy1 - iy0, 1e-6))
                    rendered.append(
                        (source_row, key, qimg, (box_x0, box_y0, span_um), img_rect_um, diameter_um, core.missing)
                    )
                return rendered, failed, False
            finally:
                reader_slot.release()

        def finish_task() -> None:
            if self._thumb_task is task:
                for _row, key, _core in pending:
                    self._thumb_inflight.discard(key)
                self._thumb_task = None
                if self._thumbnails_active() and generation == self._generation and self._has_missing_visible_thumbnails():
                    self._schedule_thumbnails()

        def on_result(payload) -> None:
            if self._closed or generation != self._generation or self._plan is None:
                finish_task()
                return
            items, failed_items, open_failed = payload
            if open_failed:
                self._record_open_failure(failed_items, generation)
                finish_task()
                return
            self._open_fail_count = 0
            updated_rows: list[int] = []
            for source_row, key, qimg, (box_x0, box_y0, span_um), img_rect_um, diameter_um, missing in items:
                pix = _render_core_thumbnail_pixmap(qimg, box_x0, box_y0, span_um, img_rect_um, diameter_um, missing)
                self._thumb_fail_counts.pop(key, None)
                self._put_cached_thumbnail(key, pix)
                self._rendered_count += 1
                updated_rows.append(source_row)
            if updated_rows:
                self.source_model.notify_thumbnails_updated(updated_rows)
            if failed_items:
                self._record_thumbnail_failures(failed_items, generation)
            finish_task()

        def on_error(_msg: str, _trace: str) -> None:
            self._record_thumbnail_failures([(r, k, c.missing) for r, k, c in pending], generation)
            finish_task()

        def on_finished() -> None:
            finish_task()

        task = CancellableTask(work)
        self._thumb_task = task
        task.signals.result.connect(on_result)
        task.signals.error.connect(on_error)
        task.signals.finished.connect(on_finished)
        self.main.runner.pool.start(task)

    def _on_double_clicked(self, proxy_index: QModelIndex) -> None:
        if not proxy_index.isValid() or self._plan is None or self._closed:
            return
        if getattr(self.main, "closing", False):
            return
        source_index = self.proxy_model.mapToSource(proxy_index)
        if not source_index.isValid():
            return
        core = self.source_model.core_at(source_index.row())
        if core is None:
            return
        reader = self.main.reader
        if reader is None or getattr(reader, "closed", False):
            self.status_label.setText("当前主切片已关闭或未加载，无法定位。")
            return
        if self._slide_token is not None and getattr(self.main, "slide_token", None) != self._slide_token:
            self.status_label.setText("主切片已切换，无法定位旧芯位。")
            return
        view = self.main.view
        co = view.coordinates
        if not co.calibrated:
            self.status_label.setText("当前切片未校准物理分辨率，无法定位。")
            return
        cx, cy = core.center_um
        diameter_um = core.diameter_um
        if not (isfinite(cx) and isfinite(cy) and isfinite(diameter_um) and diameter_um > 0):
            return
        sizes = getattr(getattr(reader, "info", None), "sizes", ())
        if not sizes:
            self.status_label.setText("当前主切片缺少有效尺寸信息，无法定位。")
            return
        width, height = sizes[0]
        if not (isfinite(float(width)) and isfinite(float(height)) and width > 0 and height > 0):
            self.status_label.setText("当前主切片缺少有效尺寸信息，无法定位。")
            return
        px_x, px_y = co.um_to_pixel(cx, cy)
        if not (
            isfinite(px_x)
            and isfinite(px_y)
            and 0.0 <= px_x <= float(width)
            and 0.0 <= px_y <= float(height)
        ):
            self.status_label.setText(
                f"芯位 {core.core_id} 坐标超出主切片第 0 层范围（{px_x:.1f}, {px_y:.1f} px），无法定位。"
            )
            return
        vp_rect = view.viewport().rect()
        short_side_px = max(1.0, float(min(vp_rect.width(), vp_rect.height())))
        target_span_um = diameter_um / TARGET_CORE_VIEWPORT_FRACTION
        diam_span_scene_px = max(
            target_span_um / max(co.x_um, 1e-9),
            target_span_um / max(co.y_um, 1e-9),
            1e-6,
        )
        zoom = view._clamp_zoom(short_side_px / diam_span_scene_px)
        center = QPointF(px_x, px_y)
        view.navigate_to(zoom, center=center)
        self.status_label.setText(f"已定位至芯位 {core.core_id}（X {cx:.1f}, Y {cy:.1f} µm）。")

    def copy_selected_rows(self) -> str:
        if self.proxy_model.rowCount() <= 0:
            return ""
        selection = self.table.selectionModel()
        selected_rows = sorted({idx.row() for idx in selection.selectedRows()}) if selection is not None else []
        if not selected_rows and selection is not None and selection.currentIndex().isValid():
            selected_rows = [selection.currentIndex().row()]
        if not selected_rows:
            self.status_label.setText("请先选中至少一行后再复制。")
            return ""
        visible_cols = [
            idx
            for idx in range(len(COLUMNS))
            if idx != COL_THUMB and not self.table.isColumnHidden(idx)
        ]
        if not visible_cols:
            self.status_label.setText("当前没有可复制的可见文本列。")
            return ""
        lines = ["\t".join(COLUMNS[c].title for c in visible_cols)]
        for p_row in selected_rows:
            row_values = [
                str(self.proxy_model.data(self.proxy_model.index(p_row, c), Qt.ItemDataRole.DisplayRole) or "")
                for c in visible_cols
            ]
            lines.append("\t".join(row_values))
        text = "\n".join(lines)
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.status_label.setText(f"已复制 {len(selected_rows)} 行（{len(visible_cols)} 列）到剪贴板。")
        return text

    def save_csv(self) -> None:
        if self._plan is None or self._save_csv_callback is None:
            return
        self._save_csv_callback()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._thumbnails_active():
            self._schedule_thumbnails()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._thumbnails_active():
            self._schedule_thumbnails()

    def _release_preview_state(self) -> None:
        self.clear_plan()

    def reject(self) -> None:
        self._release_preview_state()
        super().reject()

    def closeEvent(self, event) -> None:
        self._release_preview_state()
        super().closeEvent(event)

    def shutdown(self) -> None:
        self._closed = True
        self.clear_plan()
        self.close()
