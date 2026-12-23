"""Virtualized single-cell measurements preview table with lazy cell thumbnails."""

from __future__ import annotations

import csv
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, floor, isfinite
from os import PathLike, fspath
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from typing import Any

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QStyledItemDelegate,
    QTableView,
    QVBoxLayout,
)

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi_view import image_for_pixels
from spatial_protein_app.wsi.project_io import csv_literal
from spatial_protein_app.wsi.readers import SlideReader, open_slide
from spatial_protein_app.wsi.segmentation.models import SegmentationResult
from spatial_protein_app.wsi.tiles import color_for, compose, initial_display

THUMB_SIZE = 56
THUMB_ROW_HEIGHT = 62
COMPACT_ROW_HEIGHT = 28
MAX_THUMB_CACHE = 256
THUMB_BATCH_LIMIT = 24
MAX_THUMB_RETRIES = 1


def _safe_close_reader(reader: SlideReader | None) -> None:
    if reader is None:
        return
    try:
        reader.close()
    except Exception:
        pass


class _PrivateReaderSlot:
    """Thread-safe owner of an isolated SlideReader with non-blocking async retirement."""

    def __init__(self, key: tuple[Any, ...], factory: Callable[[Path], SlideReader], path: Path) -> None:
        self.key = key
        self._factory = factory
        self._path = path
        self._state_lock = Lock()
        self._reader: SlideReader | None = None
        self._in_use: int = 0
        self._retired: bool = False
        self._closed: bool = False

    def acquire(self, cancel: Event) -> SlideReader | None:
        """Open lazily on a worker thread and hold an active reference until release()."""
        with self._state_lock:
            if self._retired or cancel.is_set():
                return None
            self._in_use += 1
            reader = self._reader
        if reader is not None:
            return reader
        try:
            opened = self._factory(self._path)
            if opened is None:
                raise RuntimeError("private slide reader factory returned None")
        except Exception:
            with self._state_lock:
                self._in_use -= 1
            raise
        close_now = False
        existing: SlideReader | None = None
        with self._state_lock:
            if self._retired or cancel.is_set():
                self._in_use -= 1
                close_now = True
            elif self._reader is not None:
                existing = self._reader
                close_now = True
            else:
                self._reader = opened
                existing = opened
        if close_now:
            _safe_close_reader(opened)
            return existing
        return opened

    def release(self) -> None:
        """Release a worker reference; close the private reader if already retired."""
        to_close: SlideReader | None = None
        with self._state_lock:
            self._in_use = max(0, self._in_use - 1)
            if self._retired and self._in_use == 0 and not self._closed and self._reader is not None:
                to_close = self._reader
                self._reader = None
                self._closed = True
        if to_close is not None:
            _safe_close_reader(to_close)

    def retire_async(self) -> None:
        """Mark retired without ever waiting on reader.lock or native I/O."""
        to_close: SlideReader | None = None
        with self._state_lock:
            if self._retired:
                return
            self._retired = True
            if self._in_use == 0 and not self._closed and self._reader is not None:
                to_close = self._reader
                self._reader = None
                self._closed = True
        if to_close is not None:
            Thread(target=_safe_close_reader, args=(to_close,), name="wsi-thumb-reader-close", daemon=True).start()


@dataclass(frozen=True, slots=True)
class _ColumnSpec:
    key: str
    title: str
    kind: str  # "thumb" | "text" | "float2" | "float3"
    values: Any = None
    width: int = 116


def _extract_columns(result: SegmentationResult, image_name: str) -> tuple[list[_ColumnSpec], int]:
    frame = result.dataset.frame
    row_count = len(frame)
    columns: list[_ColumnSpec] = [
        _ColumnSpec("__thumbnail__", "Thumbnail", "thumb", None, 88),
        _ColumnSpec("__image__", "Image", "text", image_name, 160),
    ]
    used: set[str] = set()

    def add(key: str, title: str, kind: str, width: int) -> None:
        if key in frame.columns and key not in used:
            used.add(key)
            arr = frame[key].to_numpy(copy=False)
            columns.append(_ColumnSpec(key, title, kind, arr, width))

    add("CellID", "Object ID", "text", 122)
    add("CellType", "Classification", "text", 112)
    add("ROI", "ROI", "text", 116)
    add("X_um", "Centroid X µm", "float2", 104)
    add("Y_um", "Centroid Y µm", "float2", 104)
    add("CellArea_um2", "Cell Area µm²", "float2", 104)
    add("NucleusArea_um2", "Nucleus Area µm²", "float2", 136)

    # Channel order: prefer raw_channels metadata, then any CellMean_* columns in frame order.
    raw_channels = list(result.summary.get("raw_channels") or ())
    discovered_channels: list[str] = []
    for name in raw_channels:
        if f"CellMean_{name}" in frame.columns and name not in discovered_channels:
            discovered_channels.append(name)
    for col in frame.columns:
        if col.startswith("CellMean_"):
            ch = col.removeprefix("CellMean_")
            if ch not in discovered_channels:
                discovered_channels.append(ch)

    for ch in discovered_channels:
        add(f"CellMean_{ch}", f"Cell: {ch} mean", "float2", 116)

    add("Circularity", "Circularity", "float3", 96)
    add("Eccentricity", "Eccentricity", "float3", 104)

    for ch in discovered_channels:
        add(f"NucleusMean_{ch}", f"Nucleus: {ch} mean", "float2", 136)
        add(f"CytoplasmMean_{ch}", f"Cytoplasm: {ch} mean", "float2", 148)

    for col in frame.columns:
        if col in used:
            continue
        series = frame[col]
        kind = "float2" if np.issubdtype(series.dtype, np.floating) else "text"
        add(col, col, kind, 118)

    return columns, row_count


def _format_cell(spec: _ColumnSpec, row: int) -> str:
    if spec.kind == "thumb":
        return ""
    if spec.key == "__image__":
        return str(spec.values)
    val = spec.values[row]
    if spec.kind == "text":
        if val is None or (isinstance(val, float) and not isfinite(val)):
            return ""
        return str(val)
    try:
        num = float(val)
    except (TypeError, ValueError):
        return ""
    if not isfinite(num):
        return ""
    if spec.kind == "float3":
        return f"{num:.3f}"
    return f"{num:.2f}"


def _geometry_to_thumb_path(geometry: Any, x0_um: float, y0_um: float, span_um: float, size: int) -> QPainterPath:
    path = QPainterPath()
    if geometry is None or geometry.is_empty or span_um <= 0:
        return path
    path.setFillRule(Qt.FillRule.OddEvenFill)
    scale = size / span_um
    polygons = (
        [geometry]
        if geometry.geom_type == "Polygon"
        else list(geometry.geoms)
        if geometry.geom_type == "MultiPolygon"
        else []
    )
    for poly in polygons:
        for ring in (poly.exterior, *poly.interiors):
            coords = list(ring.coords)
            if not coords:
                continue
            fx, fy = coords[0][:2]
            path.moveTo((fx - x0_um) * scale, (fy - y0_um) * scale)
            for xy in coords[1:]:
                path.lineTo((xy[0] - x0_um) * scale, (xy[1] - y0_um) * scale)
            path.closeSubpath()
    return path


class _ThumbnailDelegate(QStyledItemDelegate):
    """Paints cached 56×56 cell thumbnails cleanly centered inside column 0."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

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
                painter.fillRect(target, QColor("#13171E"))
                painter.setPen(QPen(QColor("#333C49"), 1))
                painter.drawRect(target.adjusted(0.5, 0.5, -0.5, -0.5))
        finally:
            painter.restore()

    def sizeHint(self, option, index: QModelIndex) -> QSize:
        return QSize(THUMB_SIZE + 12, THUMB_ROW_HEIGHT)


_ROOT_INDEX = QModelIndex()


class CellDetectionsModel(QAbstractTableModel):
    """Zero-copy virtualized table model for tens of thousands of segmented cells."""

    def __init__(self, owner: CellDetectionsDialog) -> None:
        super().__init__(owner)
        self._owner = owner
        self._columns: list[_ColumnSpec] = []
        self._row_count: int = 0

    @property
    def columns(self) -> list[_ColumnSpec]:
        return self._columns

    def set_data_columns(self, columns: list[_ColumnSpec], row_count: int) -> None:
        self.beginResetModel()
        self._columns = columns
        self._row_count = row_count
        self.endResetModel()

    def clear(self) -> None:
        if not self._columns and self._row_count == 0:
            return
        self.beginResetModel()
        self._columns = []
        self._row_count = 0
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = _ROOT_INDEX) -> int:
        return 0 if parent.isValid() else self._row_count

    def columnCount(self, parent: QModelIndex = _ROOT_INDEX) -> int:
        return 0 if parent.isValid() else len(self._columns)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self._columns):
                return self._columns[section].title
            return None
        return str(section + 1)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        row, col = index.row(), index.column()
        if not (0 <= row < self._row_count and 0 <= col < len(self._columns)):
            return None
        spec = self._columns[col]
        if spec.kind == "thumb":
            if role == Qt.ItemDataRole.DecorationRole:
                return self._owner.get_cached_thumbnail(row)
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return _format_cell(spec, row)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if spec.kind in ("float2", "float3"):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return None

    def notify_thumbnails_updated(self, rows: list[int]) -> None:
        if not rows or not self._columns:
            return
        top = min(rows)
        bottom = max(rows)
        if 0 <= top <= bottom < self._row_count:
            self.dataChanged.emit(
                self.index(top, 0),
                self.index(bottom, 0),
                [Qt.ItemDataRole.DecorationRole],
            )


class CellDetectionsDialog(QDialog):
    """Virtualized single-cell measurements preview dialog with lazy async thumbnails."""

    def __init__(
        self,
        main,
        result: SegmentationResult | None = None,
        *,
        slide_name: str = "",
        reader_factory: Callable[[Path], SlideReader] | None = None,
    ) -> None:
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.reader_factory: Callable[[Path], SlideReader] | None = reader_factory
        self._result: SegmentationResult | None = None
        self._slide_name: str = slide_name
        self._generation: int = 0
        self._closed: bool = False
        self._thumb_cache: OrderedDict[int, QPixmap] = OrderedDict()
        self._thumb_inflight: set[int] = set()
        self._thumb_fail_counts: dict[int, int] = {}
        self._thumb_failed_permanently: set[int] = set()
        self._placeholder_pixmap: QPixmap | None = None
        self._private_reader_slot: _PrivateReaderSlot | None = None
        self._thumb_task: CancellableTask | None = None
        self._export_task: CancellableTask | None = None
        self._rendered_count: int = 0

        self.setWindowTitle("单细胞测量预览表")
        self.resize(1160, 680)
        self.setMinimumSize(760, 420)
        self.setStyleSheet(
            "QDialog {background:#1E222A;color:#ECEFF4;}"
            "QLabel {color:#DFE5EE;}"
            "QPushButton {background:#303744;color:#EEF2F7;border:1px solid #4A5568;border-radius:4px;padding:5px 10px;}"
            "QPushButton:hover {background:#3E4859;}"
            "QPushButton:checked {background:#365E8D;border-color:#74ACFA;color:#FFFFFF;}"
            "QPushButton:disabled {color:#7E8796;background:#262B34;}"
            "QLineEdit {background:#15181E;color:#EEF2F7;border:1px solid #4A5568;border-radius:4px;padding:4px 8px;}"
            "QTableView {background:#161920;alternate-background-color:#1D222B;color:#ECEFF4;"
            "gridline-color:#323A47;border:1px solid #434E5E;selection-background-color:#355B89;selection-color:#FFFFFF;}"
            "QTableView QTableCornerButton::section {background:#252B35;border:1px solid #434E5E;}"
            "QHeaderView::section {background:#252B35;color:#ECEFF4;border:1px solid #434E5E;padding:5px 8px;font-weight:600;}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Top toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.show_thumbs_btn = QPushButton("显示缩略图", self)
        self.show_thumbs_btn.setCheckable(True)
        self.show_thumbs_btn.setChecked(True)
        self.show_thumbs_btn.setToolTip("按需加载当前视口内细胞的局部图像与轮廓缩略图")

        self.show_ids_btn = QPushButton("显示对象 ID", self)
        self.show_ids_btn.setCheckable(True)
        self.show_ids_btn.setChecked(True)
        self.show_ids_btn.setToolTip("切换显示或隐藏 Object ID / CellID 列")

        self.save_csv_btn = QPushButton("保存 CSV...", self)
        self.save_csv_btn.setToolTip("将完整单细胞测量表安全导出为 UTF-8 CSV")

        self.copy_btn = QPushButton("复制选中行", self)
        self.copy_btn.setToolTip("以制表符分隔格式复制当前选中的行到剪贴板")

        self.status_label = QLabel("双击任意细胞行可在主切片画布中平滑定位。", self)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setStyleSheet("color:#A8B4C4;padding-left:6px;")

        for widget in (self.show_thumbs_btn, self.show_ids_btn, self.save_csv_btn, self.copy_btn):
            toolbar.addWidget(widget)
        toolbar.addWidget(self.status_label, 1)
        root.addLayout(toolbar)

        # Virtualized table view
        self.model = CellDetectionsModel(self)
        self.table = QTableView(self)
        self.table.setModel(self.model)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setWordWrap(False)
        self.table.setShowGrid(True)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.verticalHeader().setDefaultSectionSize(THUMB_ROW_HEIGHT)
        self.table.verticalHeader().setMinimumWidth(46)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setHighlightSections(False)
        self._thumb_delegate = _ThumbnailDelegate(self.table)
        self.table.setItemDelegateForColumn(0, self._thumb_delegate)
        root.addWidget(self.table, 1)

        # Bottom column filter & total count
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        filter_label = QLabel("列过滤：", self)
        self.column_filter = QLineEdit(self)
        self.column_filter.setPlaceholderText("按列名关键词实时过滤显示列（例如 DAPI、Area、Centroid）…")
        self.column_filter.setClearButtonEnabled(True)
        self.count_label = QLabel("共 0 个细胞", self)
        self.count_label.setTextFormat(Qt.TextFormat.PlainText)
        self.count_label.setStyleSheet("font-weight:600;color:#DCE6F2;padding-left:6px;")
        bottom.addWidget(filter_label)
        bottom.addWidget(self.column_filter, 1)
        bottom.addWidget(self.count_label)
        root.addLayout(bottom)

        # Debounced viewport thumbnail timer (unique parent ownership)
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(25)
        self._thumb_timer.timeout.connect(self._request_visible_thumbnails)

        # Signals
        self.show_thumbs_btn.toggled.connect(self._on_toggle_thumbs)
        self.show_ids_btn.toggled.connect(self._apply_column_visibility)
        self.column_filter.textChanged.connect(self._apply_column_visibility)
        self.save_csv_btn.clicked.connect(self.save_csv)
        self.copy_btn.clicked.connect(self.copy_selected_rows)
        self.table.doubleClicked.connect(self._on_double_clicked)
        self.table.verticalScrollBar().valueChanged.connect(self._schedule_thumbnails)

        if result is not None:
            self.set_result(result, slide_name=slide_name)

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def thumb_cache(self) -> OrderedDict[int, QPixmap]:
        return self._thumb_cache

    @property
    def rendered_thumbnail_count(self) -> int:
        return self._rendered_count

    @property
    def failed_thumbnail_rows(self) -> frozenset[int]:
        return frozenset(self._thumb_failed_permanently)

    def _placeholder_thumbnail(self) -> QPixmap:
        if self._placeholder_pixmap is None or self._placeholder_pixmap.isNull():
            pix = QPixmap(THUMB_SIZE, THUMB_SIZE)
            pix.fill(QColor("#181C24"))
            with QPainter(pix) as painter:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(QPen(QColor("#475264"), 1.0))
                painter.drawRect(QRectF(0.5, 0.5, THUMB_SIZE - 1.0, THUMB_SIZE - 1.0))
                painter.setPen(QPen(QColor("#6E7A8C"), 1.5))
                margin = 16.0
                painter.drawLine(QPointF(margin, margin), QPointF(THUMB_SIZE - margin, THUMB_SIZE - margin))
                painter.drawLine(QPointF(THUMB_SIZE - margin, margin), QPointF(margin, THUMB_SIZE - margin))
            self._placeholder_pixmap = pix
        return self._placeholder_pixmap

    def get_cached_thumbnail(self, row: int) -> QPixmap | None:
        pix = self._thumb_cache.get(row)
        if pix is not None:
            self._thumb_cache.move_to_end(row)
            return pix
        if row in self._thumb_failed_permanently:
            return self._placeholder_thumbnail()
        return None

    def _put_cached_thumbnail(self, row: int, pix: QPixmap) -> None:
        if row in self._thumb_cache:
            self._thumb_cache.move_to_end(row)
            self._thumb_cache[row] = pix
            return
        while len(self._thumb_cache) >= MAX_THUMB_CACHE:
            self._thumb_cache.popitem(last=False)
        self._thumb_cache[row] = pix

    def set_result(self, result: SegmentationResult, *, slide_name: str = "") -> None:
        self.cancel_thumbnails()
        self._thumb_cache.clear()
        self._rendered_count = 0
        self._result = result
        image_name = slide_name or (
            result.dataset.source_path.name
            if getattr(result.dataset, "source_path", None) is not None
            else self.main.reader.path.name
            if self.main.reader is not None
            else ""
        )
        self._slide_name = image_name
        columns, count = _extract_columns(result, image_name)
        self.model.set_data_columns(columns, count)
        for idx, spec in enumerate(columns):
            self.table.setColumnWidth(idx, spec.width)
        self._apply_column_visibility()
        self.table.verticalHeader().setDefaultSectionSize(
            THUMB_ROW_HEIGHT if self.show_thumbs_btn.isChecked() else COMPACT_ROW_HEIGHT
        )
        title = f"单细胞测量预览表 — {image_name}" if image_name else "单细胞测量预览表"
        self.setWindowTitle(title)
        self.count_label.setText(f"共 {count:,} 个细胞")
        self.save_csv_btn.setEnabled(count > 0 and self._export_task is None)
        self.copy_btn.setEnabled(count > 0)
        self.status_label.setText("双击任意细胞行可在主切片画布中平滑定位。")
        if self.isVisible() and self.show_thumbs_btn.isChecked():
            self._schedule_thumbnails()

    def clear_result(self) -> None:
        self.cancel_thumbnails()
        self._thumb_cache.clear()
        self._rendered_count = 0
        self._result = None
        self.model.clear()
        self.count_label.setText("共 0 个细胞")
        self.save_csv_btn.setEnabled(False)
        self.copy_btn.setEnabled(False)
        self.status_label.setText("暂无有效分割结果。")

    def invalidate_thumbnails(self) -> None:
        self.cancel_thumbnails()
        self._thumb_cache.clear()
        if self.model.rowCount() > 0:
            self.model.notify_thumbnails_updated([0, self.model.rowCount() - 1])
            if self.isVisible() and self.show_thumbs_btn.isChecked():
                self._schedule_thumbnails()

    def _retire_private_reader(self) -> None:
        slot = self._private_reader_slot
        self._private_reader_slot = None
        if slot is not None:
            slot.retire_async()

    def _private_reader_slot_for(self, main_reader: SlideReader) -> _PrivateReaderSlot | None:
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
        key = (getattr(self.main, "slide_token", None), slide_path, id(factory))
        slot = self._private_reader_slot
        if slot is not None and slot.key == key:
            return slot
        self._retire_private_reader()
        slot = _PrivateReaderSlot(key, factory, slide_path)
        self._private_reader_slot = slot
        return slot

    def _record_thumbnail_failures(self, rows: list[int], generation: int) -> None:
        if self._closed or generation != self._generation or self._result is None:
            return
        updated_rows: list[int] = []
        for r in rows:
            if r in self._thumb_failed_permanently:
                continue
            attempts = self._thumb_fail_counts.get(r, 0) + 1
            self._thumb_fail_counts[r] = attempts
            if attempts > MAX_THUMB_RETRIES:
                self._thumb_failed_permanently.add(r)
                self._put_cached_thumbnail(r, self._placeholder_thumbnail())
                updated_rows.append(r)
        if updated_rows:
            self.model.notify_thumbnails_updated(updated_rows)

    def cancel_thumbnails(self) -> None:
        self._generation += 1
        self._thumb_timer.stop()
        retire_task(self._thumb_task)
        self._thumb_task = None
        self._thumb_inflight.clear()
        self._thumb_fail_counts.clear()
        self._thumb_failed_permanently.clear()
        self._retire_private_reader()

    def _on_toggle_thumbs(self, checked: bool) -> None:
        self.table.verticalHeader().setDefaultSectionSize(THUMB_ROW_HEIGHT if checked else COMPACT_ROW_HEIGHT)
        self._apply_column_visibility()
        if checked:
            self._schedule_thumbnails()
        else:
            self.cancel_thumbnails()

    def _apply_column_visibility(self, *_args) -> None:
        keyword = self.column_filter.text().strip().casefold()
        show_thumbs = self.show_thumbs_btn.isChecked()
        show_ids = self.show_ids_btn.isChecked()
        for idx, spec in enumerate(self.model.columns):
            if spec.key == "__thumbnail__":
                hidden = not show_thumbs
            elif spec.key == "CellID":
                if not show_ids:
                    hidden = True
                elif keyword:
                    hidden = keyword not in spec.title.casefold() and keyword not in spec.key.casefold()
                else:
                    hidden = False
            else:
                if keyword:
                    hidden = keyword not in spec.title.casefold() and keyword not in spec.key.casefold()
                else:
                    hidden = False
            self.table.setColumnHidden(idx, hidden)

    def visible_row_range(self) -> tuple[int, int]:
        count = self.model.rowCount()
        if count <= 0:
            return (0, -1)
        vp_h = max(1, self.table.viewport().height())
        row_h = max(1, self.table.verticalHeader().defaultSectionSize())
        top = self.table.rowAt(0)
        if top < 0:
            top = max(0, self.table.verticalScrollBar().value() // row_h)
        bottom = self.table.rowAt(vp_h - 1)
        if bottom < 0:
            bottom = min(count - 1, top + ceil(vp_h / row_h))
        return max(0, top - 2), min(count - 1, bottom + 3)

    def _schedule_thumbnails(self, *_args) -> None:
        if (
            self._closed
            or self._result is None
            or not self.isVisible()
            or not self.show_thumbs_btn.isChecked()
            or self.main.reader is None
            or not self.main.view.coordinates.calibrated
        ):
            return
        self._thumb_timer.start()

    def _request_visible_thumbnails(self) -> None:
        if (
            self._closed
            or self._result is None
            or not self.isVisible()
            or not self.show_thumbs_btn.isChecked()
            or self.main.reader is None
            or not self.main.view.coordinates.calibrated
            or self._thumb_task is not None
        ):
            return
        start, end = self.visible_row_range()
        if end < start:
            return
        pending_rows = [
            r
            for r in range(start, end + 1)
            if r not in self._thumb_cache
            and r not in self._thumb_inflight
            and r not in self._thumb_failed_permanently
        ][:THUMB_BATCH_LIMIT]
        if not pending_rows:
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
        layer = self._result.layer_data
        centroids = layer.centroids_um
        cell_polys = layer.cell_polygons_um
        nuc_polys = layer.nucleus_polygons_um
        generation = self._generation

        specs: list[tuple[int, float, float, Any, Any]] = []
        for r in pending_rows:
            cx, cy = float(centroids[r, 0]), float(centroids[r, 1])
            cpoly = cell_polys[r] if cell_polys is not None and r < len(cell_polys) else None
            npoly = nuc_polys[r] if nuc_polys is not None and r < len(nuc_polys) else None
            specs.append((r, cx, cy, cpoly, npoly))
            self._thumb_inflight.add(r)

        def work(cancel, _progress):
            rendered: list[
                tuple[int, QImage | None, tuple[float, float, float], tuple[float, float, float, float], Any, Any]
            ] = []
            failed_rows: list[int] = []
            if cancel.is_set() or generation != self._generation:
                return rendered, failed_rows
            if reader_slot is None:
                return rendered, list(pending_rows)
            try:
                active_reader = reader_slot.acquire(cancel)
            except Exception:
                if cancel.is_set() or generation != self._generation:
                    return rendered, failed_rows
                return rendered, list(pending_rows)
            if active_reader is None:
                return rendered, failed_rows

            try:
                active_info = active_reader.info
                active_miniswhite = getattr(active_reader, "miniswhite", miniswhite)
                active_lut = lut
                if not active_lut or (not active_info.composite and len(active_lut) != len(active_info.channels)):
                    active_lut = initial_display(active_reader)
                for r, cx, cy, cpoly, npoly in specs:
                    if cancel.is_set() or generation != self._generation:
                        break
                    if cpoly is not None and not cpoly.is_empty:
                        minx, miny, maxx, maxy = cpoly.bounds
                        ux = 0.5 * (minx + maxx)
                        uy = 0.5 * (miny + maxy)
                        half_um = max(10.0, max(maxx - minx, maxy - miny) * 1.15)
                    else:
                        ux, uy = cx, cy
                        half_um = 14.0
                    box_x0, box_y0 = ux - half_um, uy - half_um
                    span_um = 2.0 * half_um
                    px0, py0 = coords.um_to_pixel(box_x0, box_y0)
                    px1, py1 = coords.um_to_pixel(box_x0 + span_um, box_y0 + span_um)
                    span_px = max(abs(px1 - px0), abs(py1 - py0), 1.0)
                    # Pick coarsest pyramid level whose patch still has >= THUMB_SIZE pixels.
                    level = 0
                    for idx, (sx_i, sy_i) in enumerate(active_info.scales):
                        if span_px / max(sx_i, sy_i) >= THUMB_SIZE:
                            level = idx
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
                            failed_rows.append(r)
                            continue
                        ix0, iy0 = coords.pixel_to_um(rx0 * sx, ry0 * sy)
                        ix1, iy1 = coords.pixel_to_um(rx1 * sx, ry1 * sy)
                        img_rect_um = (ix0, iy0, max(ix1 - ix0, 1e-6), max(iy1 - iy0, 1e-6))
                    rendered.append((r, qimg, (box_x0, box_y0, span_um), img_rect_um, cpoly, npoly))
                return rendered, failed_rows
            finally:
                reader_slot.release()

        def finish_task() -> None:
            if self._thumb_task is task:
                for r in pending_rows:
                    self._thumb_inflight.discard(r)
                self._thumb_task = None
                if not self._closed and generation == self._generation and self.isVisible():
                    s2, e2 = self.visible_row_range()
                    if any(
                        r not in self._thumb_cache and r not in self._thumb_failed_permanently
                        for r in range(s2, e2 + 1)
                    ):
                        self._schedule_thumbnails()

        def on_result(payload):
            if self._closed or generation != self._generation or self._result is None:
                finish_task()
                return
            items, failed_rows = payload
            updated_rows: list[int] = []
            layer_data = self._result.layer_data
            class_labels = layer_data.class_labels
            class_colors = layer_data.class_colors
            for r, qimg, (box_x0, box_y0, span_um), (ix0, iy0, iw, ih), cpoly, npoly in items:
                pix = QPixmap(THUMB_SIZE, THUMB_SIZE)
                pix.fill(QColor("#0F1218"))
                with QPainter(pix) as painter:
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    if qimg is not None and not qimg.isNull() and span_um > 0:
                        scale = THUMB_SIZE / span_um
                        dest = QRectF((ix0 - box_x0) * scale, (iy0 - box_y0) * scale, iw * scale, ih * scale)
                        painter.drawImage(dest, qimg, QRectF(qimg.rect()))
                    if cpoly is not None:
                        cpath = _geometry_to_thumb_path(cpoly, box_x0, box_y0, span_um, THUMB_SIZE)
                        pen = QPen(QColor("#FF3B30"), 1.5)
                        painter.setPen(pen)
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawPath(cpath)
                    if npoly is not None:
                        npath = _geometry_to_thumb_path(npoly, box_x0, box_y0, span_um, THUMB_SIZE)
                        label = str(class_labels[r]) if r < len(class_labels) else ""
                        color_hex = class_colors.get(label) or color_for(label, 0)
                        ncolor = QColor(color_hex).lighter(155)
                        ncolor.setAlpha(210)
                        npen = QPen(ncolor, 1.0, Qt.PenStyle.DashLine)
                        painter.setPen(npen)
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawPath(npath)
                self._thumb_fail_counts.pop(r, None)
                self._put_cached_thumbnail(r, pix)
                self._rendered_count += 1
                updated_rows.append(r)
            if updated_rows:
                self.model.notify_thumbnails_updated(updated_rows)
            if failed_rows:
                self._record_thumbnail_failures(failed_rows, generation)
            finish_task()

        def on_error(_msg: str, _trace: str) -> None:
            self._record_thumbnail_failures(pending_rows, generation)
            finish_task()

        def on_finished():
            finish_task()

        task = CancellableTask(work)
        self._thumb_task = task
        task.signals.result.connect(on_result)
        task.signals.error.connect(on_error)
        task.signals.finished.connect(on_finished)
        self.main.runner.pool.start(task)

    def _on_double_clicked(self, index: QModelIndex) -> None:
        if not index.isValid() or self._result is None:
            return
        row = index.row()
        centroids = self._result.layer_data.centroids_um
        if not (0 <= row < len(centroids)):
            return
        x_um, y_um = float(centroids[row, 0]), float(centroids[row, 1])
        if hasattr(self.main, "focus_cell_um"):
            self.main.focus_cell_um(x_um, y_um)
        elif self.main.reader is not None and self.main.view.coordinates.calibrated:
            px, py = self.main.view.coordinates.um_to_pixel(x_um, y_um)
            self.main.view.navigate_to(max(self.main.view.zoom, 2.0), center=QPointF(px, py))
        self.status_label.setText(f"已定位至第 {row + 1:,} 个细胞（X {x_um:.2f}, Y {y_um:.2f} µm）。")

    def copy_selected_rows(self) -> str:
        if self.model.rowCount() <= 0:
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
            for idx, spec in enumerate(self.model.columns)
            if spec.key != "__thumbnail__" and not self.table.isColumnHidden(idx)
        ]
        if not visible_cols:
            return ""
        lines = ["\t".join(self.model.columns[c].title for c in visible_cols)]
        for r in selected_rows:
            lines.append("\t".join(_format_cell(self.model.columns[c], r) for c in visible_cols))
        text = "\n".join(lines)
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.status_label.setText(f"已复制 {len(selected_rows):,} 行（{len(visible_cols)} 列）到剪贴板。")
        return text

    def export_csv_to_path(self, path: Path) -> None:
        """Write complete measurement columns safely (CSV-injection escaped, UTF-8 BOM)."""
        if self._result is None:
            return
        export_cols = [spec for spec in self.model.columns if spec.key != "__thumbnail__"]
        row_count = self.model.rowCount()
        with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
            pending = Path(temp.name)
        try:
            with pending.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([csv_literal(spec.title) for spec in export_cols])
                for r in range(row_count):
                    row_vals = []
                    for spec in export_cols:
                        if spec.key == "__image__":
                            row_vals.append(csv_literal(str(spec.values)))
                        elif spec.kind == "text":
                            val = spec.values[r]
                            row_vals.append("" if val is None else csv_literal(str(val)))
                        else:
                            val = spec.values[r]
                            try:
                                num = float(val)
                            except (TypeError, ValueError):
                                row_vals.append("")
                            else:
                                row_vals.append("" if not isfinite(num) else num)
                    writer.writerow(row_vals)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    def save_csv(self) -> None:
        if self._result is None or self._export_task is not None:
            return
        default_name = f"{Path(self._slide_name).stem}_detections.csv" if self._slide_name else "detections.csv"
        name, _ = QFileDialog.getSaveFileName(self, "保存单细胞测量表 CSV", default_name, "CSV (*.csv)")
        if not name:
            return
        path = Path(name)
        if path.suffix.casefold() != ".csv":
            path = path.with_name(path.name + ".csv")
            if path.exists():
                self.status_label.setText("目标文件已存在，请在保存对话框中明确选择后覆盖。")
                return
        try:
            self.export_csv_to_path(path)
        except OSError as exc:
            self.status_label.setText(f"导出失败：{exc}")
        else:
            self.status_label.setText(f"已保存单细胞测量表：{path.name}")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._schedule_thumbnails()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._schedule_thumbnails()

    def _release_preview_state(self) -> None:
        self.clear_result()

    def reject(self) -> None:
        self._release_preview_state()
        super().reject()

    def closeEvent(self, event) -> None:
        self._release_preview_state()
        super().closeEvent(event)

    def shutdown(self) -> None:
        self._closed = True
        self.clear_result()
        retire_task(self._export_task)
        self._export_task = None
        self.close()
