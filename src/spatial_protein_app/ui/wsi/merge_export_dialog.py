"""Asynchronous multi-round registered OME-TIFF merge export dialog."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.wsi.layer_manager import LayerKind
from spatial_protein_app.wsi.readers import SlideReader, open_slide
from spatial_protein_app.wsi.registration_merge import (
    MergeExportConfig,
    MergeExportResult,
    RegisteredRoundInput,
    export_merged_ome_tiff,
)

MAX_MERGED_CHANNELS = 32
STALE_STATE_NOTICE = "检测到切片、图层或配准参数已变化，已刷新列表，请核对后重新点击导出"

COMPRESSION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("ZSTD（无损推荐）", "zstd"),
    ("LZW（无损）", "lzw"),
)

INTERPOLATION_OPTIONS: tuple[tuple[str, int], ...] = (
    ("双线性（平滑推荐）", 1),
    ("最近邻（保留原值）", 0),
)


@dataclass(frozen=True, slots=True)
class RoundLayerOption:
    """In-memory snapshot of one loaded multi-round scan layer (no disk probing)."""

    key: str
    round_label: str
    name: str
    path: Path
    channel_count: int
    channels: tuple[str, ...]
    confirmed: bool
    dx_px: float
    dy_px: float
    angle_deg: float
    scale: float


@dataclass(frozen=True, slots=True)
class _LiveExportState:
    """In-memory state signature used to detect stale non-modal dialog snapshots."""

    base_path: Path | None
    base_channel_count: int
    base_channels: tuple[str, ...]
    coordinates: tuple[bool, float, float] | None
    rounds: tuple[RoundLayerOption, ...]
    roi_signature: tuple[str, str, float, bytes | None] | None


def _roi_signature(roi: Any) -> tuple[str, str, float, bytes | None] | None:
    if roi is None:
        return None
    geom = getattr(roi, "geometry", None)
    wkb = bytes(geom.wkb) if geom is not None and hasattr(geom, "wkb") else None
    return (
        str(getattr(roi, "annotation_id", "")),
        str(getattr(roi, "name", "")),
        float(getattr(roi, "area_um2", 0.0)),
        wkb,
    )


def _clean_slide_stem(path: Path) -> str:
    name = path.name
    lowered = name.casefold()
    for suffix in (".ome.tiff", ".ome.tif", ".pyramid.ome.tiff", ".tiff", ".tif", ".mrxs", ".svs"):
        if lowered.endswith(suffix):
            return name[: -len(suffix)] or path.stem
    return path.stem or "slide"


def _default_output_path(base_path: Path, total_channels: int) -> Path:
    stem = _clean_slide_stem(base_path)
    return base_path.parent / f"{stem}_merged_{total_channels}ch.ome.tiff"


def _format_export_summary(result: MergeExportResult) -> str:
    pixel_text = (
        f"{result.pixel_size_um[0]:.5g} × {result.pixel_size_um[1]:.5g} µm/px"
        if result.pixel_size_um is not None
        else "未校准"
    )
    lines = [
        f"导出文件：{result.output_path.name}",
        f"图像尺寸：{result.width:,} × {result.height:,} px · 共 {len(result.channels)} 通道 · {result.dtype}",
        f"物理分辨率：{pixel_text} · 耗时 {result.elapsed_ms / 1000.0:.2f} s",
    ]
    qc = result.dapi_qc
    if isinstance(qc, dict):
        pearson = qc.get("pearson")
        res_px = qc.get("residual_px")
        res_um = qc.get("residual_um")
        parts: list[str] = []
        if pearson is not None:
            parts.append(f"相关系数 r = {float(pearson):.4f}")
        if res_px is not None:
            um_text = f" / {float(res_um):.4f} µm" if res_um is not None else ""
            parts.append(f"亚像素残差 {float(res_px):.3f} px{um_text}")
        qc_text = " · ".join(parts) if parts else "已完成"
        lines.append(f"双轮 DAPI 对齐质控：{qc_text}")
    else:
        lines.append("双轮 DAPI 对齐质控：未检测到可测量的双轮 DAPI 纹理")
    return "\n".join(lines)


class MergeExportDialog(QDialog):
    """Export the primary slide and selected registered rounds to one pyramid OME-TIFF."""

    open_exported_requested = Signal(object)

    def __init__(
        self,
        controller,
        *,
        reader_factory: Callable[[Path], SlideReader] | None = None,
        open_slide_callback: Callable[[Path], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent if parent is not None else controller.main, Qt.WindowType.Window)
        self.controller = controller
        self.main = controller.main
        self.reader_factory: Callable[[Path], SlideReader] | None = reader_factory
        self.open_slide_callback: Callable[[Path], Any] | None = open_slide_callback
        self._export_task: CancellableTask | None = None
        self._generation: int = 0
        self._closed: bool = False
        self._last_result: MergeExportResult | None = None
        self._output_customized: bool = False
        self._round_options: list[RoundLayerOption] = []
        self._round_checks: dict[str, QCheckBox] = {}
        self._base_channel_count: int = 0
        self._base_path: Path | None = None
        self._snapshot_roi: tuple[str, str, float, bytes | None] | None = None
        self._snapshot_state: _LiveExportState | None = None

        self.setWindowTitle("导出融合 OME-TIFF · 多轮配准合并")
        self.resize(620, 620)
        self.setMinimumSize(540, 520)
        self.setStyleSheet(
            "QDialog {background:#1E222A;color:#ECEFF4;}"
            "QGroupBox {border:1px solid #434E5E;border-radius:6px;margin-top:10px;padding:10px 10px 8px 10px;"
            "font-weight:600;color:#DCE6F2;}"
            "QGroupBox::title {subcontrol-origin:margin;left:10px;padding:0 6px;color:#9AC4F8;}"
            "QLabel {color:#DFE5EE;}"
            "QCheckBox, QRadioButton {color:#ECEFF4;spacing:6px;}"
            "QCheckBox:disabled, QRadioButton:disabled {color:#7E8796;}"
            "QComboBox, QLineEdit {background:#15181E;color:#EEF2F7;border:1px solid #4A5568;"
            "border-radius:4px;padding:5px 8px;}"
            "QComboBox QAbstractItemView {background:#232933;color:#EEF2F7;"
            "selection-background-color:#355B89;selection-color:#FFFFFF;}"
            "QPushButton {background:#303744;color:#EEF2F7;border:1px solid #4A5568;"
            "border-radius:4px;padding:6px 12px;font-weight:500;}"
            "QPushButton:hover {background:#3E4859;}"
            "QPushButton:disabled {color:#7E8796;background:#262B34;border-color:#3A4250;}"
            "QPushButton#mergePrimaryBtn {background:#2E639E;border-color:#6BA5E7;color:#FFFFFF;font-weight:600;}"
            "QPushButton#mergePrimaryBtn:hover {background:#3A75B8;}"
            "QPushButton#mergePrimaryBtn:disabled {background:#262B34;border-color:#3A4250;color:#7E8796;}"
            "QPushButton#mergeOpenBtn {background:#266B4F;border-color:#53B48B;color:#FFFFFF;font-weight:600;}"
            "QPushButton#mergeOpenBtn:hover {background:#2F805F;}"
            "QPushButton#mergeOpenBtn:disabled {background:#262B34;border-color:#3A4250;color:#7E8796;}"
            "QProgressBar {background:#15181E;color:#EEF2F7;border:1px solid #4A5568;border-radius:4px;"
            "text-align:center;min-height:20px;}"
            "QProgressBar::chunk {background:#3B7AC7;border-radius:3px;}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # 1. Rounds selection
        rounds_box = QGroupBox("参与合并的多轮扫描层", self)
        rounds_layout = QVBoxLayout(rounds_box)
        rounds_layout.setSpacing(6)

        self.rounds_scroll = QScrollArea(rounds_box)
        self.rounds_scroll.setWidgetResizable(True)
        self.rounds_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.rounds_scroll.setMinimumHeight(96)
        self.rounds_scroll.setMaximumHeight(168)
        self.rounds_host = QWidget(self.rounds_scroll)
        self.rounds_host.setObjectName("mergeRoundsHost")
        self.rounds_host.setStyleSheet(
            "QWidget#mergeRoundsHost {background:#161A21;border:1px solid #353E4D;border-radius:4px;}"
        )
        self.rounds_list_layout = QVBoxLayout(self.rounds_host)
        self.rounds_list_layout.setContentsMargins(8, 8, 8, 8)
        self.rounds_list_layout.setSpacing(6)
        self.rounds_scroll.setWidget(self.rounds_host)
        rounds_layout.addWidget(self.rounds_scroll)

        self.channel_preview_label = QLabel("", rounds_box)
        self.channel_preview_label.setObjectName("mergeChannelPreview")
        self.channel_preview_label.setTextFormat(Qt.TextFormat.PlainText)
        self.channel_preview_label.setWordWrap(True)
        self.channel_preview_label.setStyleSheet(
            "background:#242C38;color:#9AD1FF;border:1px solid #3B4F6B;border-radius:4px;padding:6px 8px;font-weight:600;"
        )
        rounds_layout.addWidget(self.channel_preview_label)
        root.addWidget(rounds_box)

        # 2. Scope selection
        scope_box = QGroupBox("导出范围", self)
        scope_layout = QVBoxLayout(scope_box)
        scope_layout.setSpacing(6)
        self.scope_group = QButtonGroup(self)
        self.scope_overlap_radio = QRadioButton("全重合区域（推荐：仅保留主切片与已选轮次共同重叠区）", scope_box)
        self.scope_roi_radio = QRadioButton("当前锁定 ROI", scope_box)
        self.scope_group.addButton(self.scope_overlap_radio)
        self.scope_group.addButton(self.scope_roi_radio)
        self.scope_overlap_radio.setChecked(True)
        scope_layout.addWidget(self.scope_overlap_radio)
        scope_layout.addWidget(self.scope_roi_radio)

        self.roi_hint_label = QLabel("", scope_box)
        self.roi_hint_label.setObjectName("mergeRoiHint")
        self.roi_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        self.roi_hint_label.setWordWrap(True)
        self.roi_hint_label.setStyleSheet("color:#A8B4C4;padding-left:20px;")
        scope_layout.addWidget(self.roi_hint_label)
        root.addWidget(scope_box)

        # 3. Parameters & Output path
        params_box = QGroupBox("导出参数与输出文件", self)
        params_form = QFormLayout(params_box)
        params_form.setSpacing(8)
        params_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.compression_combo = QComboBox(params_box)
        for caption, value in COMPRESSION_OPTIONS:
            self.compression_combo.addItem(caption, value)
        params_form.addRow("压缩格式", self.compression_combo)

        self.interpolation_combo = QComboBox(params_box)
        for caption, order in INTERPOLATION_OPTIONS:
            self.interpolation_combo.addItem(caption, order)
        params_form.addRow("插值方式", self.interpolation_combo)

        path_row = QHBoxLayout()
        path_row.setSpacing(6)
        self.output_path_edit = QLineEdit(params_box)
        self.output_path_edit.setPlaceholderText("选择或输入融合 OME-TIFF 输出路径…")
        self.output_path_edit.textEdited.connect(self._on_output_edited)
        self.output_path_edit.textChanged.connect(self._update_controls_state)
        self.browse_btn = QPushButton("浏览…", params_box)
        self.browse_btn.clicked.connect(self._browse_output)
        path_row.addWidget(self.output_path_edit, 1)
        path_row.addWidget(self.browse_btn)
        params_form.addRow("输出路径", path_row)
        root.addWidget(params_box)

        # 4. Progress & QC summary
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        self.status_label = QLabel("请选择参与合并的轮次与参数，然后点击「开始导出」。", self)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color:#B8C4D4;")
        root.addWidget(self.status_label)

        self.summary_label = QLabel("", self)
        self.summary_label.setObjectName("mergeExportSummary")
        self.summary_label.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            "background:#17222D;color:#E6F2FF;border:1px solid #3C5D82;border-radius:5px;padding:8px 10px;"
        )
        self.summary_label.hide()
        root.addWidget(self.summary_label)

        # 5. Action buttons
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.open_in_canvas_btn = QPushButton("在主画布打开核验", self)
        self.open_in_canvas_btn.setObjectName("mergeOpenBtn")
        self.open_in_canvas_btn.setEnabled(False)
        self.open_in_canvas_btn.clicked.connect(self._open_exported_in_canvas)
        actions.addWidget(self.open_in_canvas_btn)
        actions.addStretch(1)

        self.export_btn = QPushButton("开始导出", self)
        self.export_btn.setObjectName("mergePrimaryBtn")
        self.export_btn.clicked.connect(self.start_export)
        self.cancel_btn = QPushButton("取消导出", self)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_export)
        self.close_btn = QPushButton("关闭", self)
        self.close_btn.clicked.connect(self.close)
        actions.addWidget(self.export_btn)
        actions.addWidget(self.cancel_btn)
        actions.addWidget(self.close_btn)
        root.addLayout(actions)

        install_wheel_guard(self)

        annotation_state = getattr(self.main, "annotation_state", None)
        if annotation_state is not None and hasattr(annotation_state, "active_analysis_roi_changed"):
            annotation_state.active_analysis_roi_changed.connect(self._on_roi_changed)

        self.refresh_state()

    @property
    def is_exporting(self) -> bool:
        return self._export_task is not None

    @property
    def last_result(self) -> MergeExportResult | None:
        return self._last_result

    @property
    def round_options(self) -> tuple[RoundLayerOption, ...]:
        return tuple(self._round_options)

    @property
    def round_checkboxes(self) -> dict[str, QCheckBox]:
        return dict(self._round_checks)

    def _collect_round_options(self) -> list[RoundLayerOption]:
        options: list[RoundLayerOption] = []
        round_num = 2
        for layer in self.controller.stack.layers():
            if layer.kind != LayerKind.ROUND:
                continue
            engine = self.controller.engines.get(layer.key)
            if engine is None or engine.reader is None:
                continue
            info = engine.reader.info
            dx, dy, angle, scale = self.controller.scan_offsets.get(layer.key, (0.0, 0.0, 0.0, 1.0))
            options.append(
                RoundLayerOption(
                    key=layer.key,
                    round_label=f"R{round_num}",
                    name=layer.name,
                    path=Path(engine.reader.path),
                    channel_count=len(info.channels),
                    channels=tuple(info.channels),
                    confirmed=layer.key in self.controller.registered_scans,
                    dx_px=float(dx),
                    dy_px=float(dy),
                    angle_deg=float(angle),
                    scale=float(scale),
                )
            )
            round_num += 1
        return options

    def _coordinates_signature(self) -> tuple[bool, float, float] | None:
        view = getattr(self.main, "view", None)
        co = getattr(view, "coordinates", None)
        if co is None:
            return None
        return (bool(getattr(co, "calibrated", False)), float(co.x_um), float(co.y_um))

    def _capture_live_state(self) -> _LiveExportState:
        """Read current slide, coordinates, rounds, and locked ROI strictly from memory."""
        main_reader = self.main.reader
        if main_reader is not None:
            base_path: Path | None = Path(main_reader.path)
            base_channels = tuple(main_reader.info.channels)
            base_channel_count = len(base_channels)
        else:
            base_path = None
            base_channels = ()
            base_channel_count = 0
        return _LiveExportState(
            base_path=base_path,
            base_channel_count=base_channel_count,
            base_channels=base_channels,
            coordinates=self._coordinates_signature(),
            rounds=tuple(self._collect_round_options()),
            roi_signature=_roi_signature(self._active_roi()),
        )

    def refresh_state(self) -> None:
        """Rebuild round checkboxes, channel preview, and ROI availability from controller state."""
        while self.rounds_list_layout.count():
            item = self.rounds_list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._round_checks.clear()

        live_state = self._capture_live_state()
        self._base_channel_count = live_state.base_channel_count
        self._base_path = live_state.base_path
        self._round_options = list(live_state.rounds)
        self._snapshot_roi = live_state.roi_signature
        self._snapshot_state = live_state

        if not self._round_options:
            empty = QLabel("当前尚未加载多轮扫描层。请先在图层管理中点击「+ 多轮扫描」加载待合并切片。", self.rounds_host)
            empty.setTextFormat(Qt.TextFormat.PlainText)
            empty.setWordWrap(True)
            empty.setStyleSheet("color:#9AA6B5;")
            self.rounds_list_layout.addWidget(empty)
        else:
            for opt in self._round_options:
                status = "已确认配准" if opt.confirmed else "未确认"
                caption = f"{opt.round_label} · {opt.name}（{opt.channel_count} 通道 · {status}）"
                check = QCheckBox(caption, self.rounds_host)
                check.setChecked(opt.confirmed)
                check.setToolTip(
                    f"通道：{'、'.join(opt.channels)}\n"
                    f"配准状态：{status}\n"
                    f"变换：dx={opt.dx_px:.2f} px, dy={opt.dy_px:.2f} px, angle={opt.angle_deg:.3f}°, scale={opt.scale:.5f}"
                )
                check.toggled.connect(self._on_selection_changed)
                self.rounds_list_layout.addWidget(check)
                self._round_checks[opt.key] = check
        self.rounds_list_layout.addStretch(1)

        self._refresh_roi_state()
        self._on_selection_changed()

    def _on_roi_changed(self, _record: Any = None) -> None:
        if not self._closed and isValid(self):
            self._refresh_roi_state()

    def _active_roi(self):
        annotation_state = getattr(self.main, "annotation_state", None)
        return annotation_state.active_roi if annotation_state is not None else None

    def _refresh_roi_state(self) -> None:
        roi = self._active_roi()
        calibrated = bool(getattr(self.main.view.coordinates, "calibrated", False))
        valid_roi = roi is not None and getattr(roi, "area_um2", 0.0) > 0 and calibrated
        if valid_roi:
            self.scope_roi_radio.setEnabled(not self.is_exporting)
            self.scope_roi_radio.setText(f"当前锁定 ROI（{roi.name} · {roi.area_um2 / 1e6:,.4g} mm²）")
            self.scope_roi_radio.setToolTip(f"仅导出锁定分析区域「{roi.name}」的融合多通道图像。")
            self.roi_hint_label.setText("已检测到主画布锁定的面状 ROI，可仅导出该区域。")
        else:
            if self.scope_roi_radio.isChecked():
                self.scope_overlap_radio.setChecked(True)
            self.scope_roi_radio.setEnabled(False)
            self.scope_roi_radio.setText("当前锁定 ROI（未锁定不可用）")
            if roi is None or getattr(roi, "area_um2", 0.0) <= 0:
                reason = "当前未锁定面状 ROI：请先在主画布标注列表锁定分析区域后再选择此范围。"
            else:
                reason = "主切片尚未校准物理像素尺寸 (µm/px)，无法按微米 ROI 范围导出。"
            self.scope_roi_radio.setToolTip(reason)
            self.roi_hint_label.setText(reason)

    def selected_rounds(self) -> list[RoundLayerOption]:
        return [opt for opt in self._round_options if opt.key in self._round_checks and self._round_checks[opt.key].isChecked()]

    def selected_scope(self) -> str:
        return "roi" if self.scope_roi_radio.isChecked() and self.scope_roi_radio.isEnabled() else "overlap"

    def current_config(self) -> MergeExportConfig:
        scope = self.selected_scope()
        compression = str(self.compression_combo.currentData() or "zstd")
        order = int(self.interpolation_combo.currentData())
        return MergeExportConfig(
            scope=scope,  # type: ignore[arg-type]
            compression=compression,  # type: ignore[arg-type]
            interpolation_order=0 if order == 0 else 1,
        )

    def _on_output_edited(self, _text: str) -> None:
        self._output_customized = True

    def _on_selection_changed(self, *_args: Any) -> None:
        selected = self.selected_rounds()
        total = self._base_channel_count + sum(opt.channel_count for opt in selected)
        if self._base_channel_count <= 0:
            self.channel_preview_label.setText("未打开主切片，无法计算合并通道数。")
        elif not selected:
            self.channel_preview_label.setText(
                f"主切片 {self._base_channel_count} 通道（请至少勾选一轮扫描层以预览合并总通道数）"
            )
        else:
            expr = " + ".join([str(self._base_channel_count), *(str(opt.channel_count) for opt in selected)])
            if total > MAX_MERGED_CHANNELS:
                self.channel_preview_label.setText(
                    f"合并后总通道数：{expr} = {total} 通道（超过 {MAX_MERGED_CHANNELS} 通道上限，请减少勾选轮次）"
                )
            else:
                self.channel_preview_label.setText(f"合并后总通道数：{expr} = {total} 通道")

        if self._base_path is not None and not self._output_customized:
            suggested = _default_output_path(self._base_path, max(total, self._base_channel_count))
            self.output_path_edit.setText(str(suggested))
        self._update_controls_state()

    def _update_controls_state(self, *_args: Any) -> None:
        busy = self.is_exporting
        selected = self.selected_rounds()
        total = self._base_channel_count + sum(opt.channel_count for opt in selected)
        has_output = bool(self.output_path_edit.text().strip())
        can_export = (
            not busy
            and self._base_path is not None
            and bool(selected)
            and 0 < total <= MAX_MERGED_CHANNELS
            and has_output
        )
        self.export_btn.setEnabled(can_export)
        self.cancel_btn.setEnabled(busy)
        self.browse_btn.setEnabled(not busy)
        self.output_path_edit.setEnabled(not busy)
        self.compression_combo.setEnabled(not busy)
        self.interpolation_combo.setEnabled(not busy)
        self.scope_overlap_radio.setEnabled(not busy)
        for check in self._round_checks.values():
            check.setEnabled(not busy)
        if busy:
            self.scope_roi_radio.setEnabled(False)
            self.open_in_canvas_btn.setEnabled(False)
        else:
            self._refresh_roi_state()
            self.open_in_canvas_btn.setEnabled(self._last_result is not None)

    def _browse_output(self) -> None:
        initial = self.output_path_edit.text().strip()
        if not initial and self._base_path is not None:
            initial = str(_default_output_path(self._base_path, max(self._base_channel_count, 1)))
        picked, _ = QFileDialog.getSaveFileName(
            self,
            "保存融合 OME-TIFF",
            initial,
            "OME-TIFF (*.ome.tiff *.ome.tif);;TIFF (*.tiff *.tif)",
        )
        if not picked:
            return
        lower = picked.casefold()
        if not (lower.endswith(".tif") or lower.endswith(".tiff")):
            picked = picked + ".ome.tiff"
        self._output_customized = True
        self.output_path_edit.setText(picked)

    def start_export(self) -> bool:
        """Start asynchronous merge export using isolated private readers."""
        if self._closed or self.is_exporting:
            return False
        live_state = self._capture_live_state()
        if (
            self._snapshot_state is None
            or live_state != self._snapshot_state
            or live_state.roi_signature != self._snapshot_roi
        ):
            self.refresh_state()
            self.status_label.setText(STALE_STATE_NOTICE)
            return False
        main_reader = self.main.reader
        selected = self.selected_rounds()
        raw_output = self.output_path_edit.text().strip()
        total = self._base_channel_count + sum(opt.channel_count for opt in selected)
        if main_reader is None or not selected or not raw_output or total > MAX_MERGED_CHANNELS:
            return False

        # Snapshot immutable metadata on GUI thread (zero disk probing, zero shared reader use in worker).
        base_path = Path(main_reader.path)
        coordinates = self.main.view.coordinates
        config = self.current_config()
        roi = self._active_roi() if config.scope == "roi" else None
        output_path = Path(raw_output)
        round_specs = tuple(
            (opt.path, opt.round_label, opt.dx_px, opt.dy_px, opt.angle_deg, opt.scale)
            for opt in selected
        )
        factory: Callable[[Path], SlideReader] = self.reader_factory or open_slide

        self._generation += 1
        generation = self._generation
        self._last_result = None
        self.summary_label.hide()
        self.progress_bar.setValue(0)
        self.status_label.setText("正在后台独立打开切片并流式合并导出…")

        def work(cancel, progress) -> MergeExportResult:
            private_readers: list[SlideReader] = []
            try:
                if cancel.is_set():
                    raise InterruptedError("配准合并导出已取消。")
                progress(0, "正在独立打开只读切片句柄…")
                fixed_private = factory(base_path)
                private_readers.append(fixed_private)
                if cancel.is_set():
                    raise InterruptedError("配准合并导出已取消。")
                round_inputs: list[RegisteredRoundInput] = []
                for round_path, label, dx_px, dy_px, angle_deg, scale in round_specs:
                    if cancel.is_set():
                        raise InterruptedError("配准合并导出已取消。")
                    moving_private = factory(round_path)
                    private_readers.append(moving_private)
                    round_inputs.append(
                        RegisteredRoundInput(
                            reader=moving_private,
                            label=label,
                            dx_px=dx_px,
                            dy_px=dy_px,
                            angle_deg=angle_deg,
                            scale=scale,
                        )
                    )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                return export_merged_ome_tiff(
                    fixed_private,
                    round_inputs,
                    output_path,
                    config,
                    roi=roi,
                    coordinates=coordinates,
                    cancel=cancel,
                    progress=progress,
                )
            finally:
                for reader in reversed(private_readers):
                    try:
                        reader.close()
                    except Exception:
                        pass

        task = CancellableTask(work)
        self._export_task = task
        self._update_controls_state()

        task.signals.progress.connect(lambda pct, msg: self._on_progress(generation, pct, msg))
        task.signals.result.connect(lambda res: self._on_result(generation, res))
        task.signals.error.connect(lambda msg, _trace: self._on_error(generation, msg))
        task.signals.cancelled.connect(lambda: self._on_cancelled(generation))
        task.signals.finished.connect(lambda: self._on_finished(task, generation))
        self.main.runner.pool.start(task)
        return True

    def cancel_export(self) -> None:
        if self._export_task is None:
            return
        self._export_task.cancel()
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("正在取消导出并清理临时文件…")

    def _on_progress(self, generation: int, percent: int, message: str) -> None:
        if self._closed or generation != self._generation or not isValid(self):
            return
        self.progress_bar.setValue(percent)
        if message:
            self.status_label.setText(message)

    def _on_result(self, generation: int, result: MergeExportResult) -> None:
        if self._closed or generation != self._generation or not isValid(self):
            return
        self._last_result = result
        self.progress_bar.setValue(100)
        self.status_label.setText("融合 OME-TIFF 导出完成，可点击「在主画布打开核验」查看合并结果。")
        self.summary_label.setText(_format_export_summary(result))
        self.summary_label.show()

    def _on_error(self, generation: int, message: str) -> None:
        if self._closed or generation != self._generation or not isValid(self):
            return
        self.status_label.setText(f"导出失败：{message}")

    def _on_cancelled(self, generation: int) -> None:
        if self._closed or generation != self._generation or not isValid(self):
            return
        self.status_label.setText("已取消融合导出。")

    def _on_finished(self, task: CancellableTask, generation: int) -> None:
        if self._export_task is task:
            self._export_task = None
        if not self._closed and generation == self._generation and isValid(self):
            self._update_controls_state()

    def _open_exported_in_canvas(self) -> None:
        if self._last_result is None:
            return
        target = self._last_result.output_path
        self.open_exported_requested.emit(target)
        if self.open_slide_callback is not None:
            self.open_slide_callback(target)
        elif hasattr(self.main, "load_slide"):
            self.main.load_slide(target)
        if not self.is_exporting:
            self.accept()

    def _retire_export(self) -> None:
        self._generation += 1
        task = self._export_task
        self._export_task = None
        retire_task(task)

    def _disconnect_signals(self) -> None:
        annotation_state = getattr(self.main, "annotation_state", None)
        if annotation_state is not None and hasattr(annotation_state, "active_analysis_roi_changed"):
            try:
                annotation_state.active_analysis_roi_changed.disconnect(self._on_roi_changed)
            except (RuntimeError, TypeError):
                pass

    def reject(self) -> None:
        self._retire_export()
        super().reject()

    def closeEvent(self, event) -> None:
        self._retire_export()
        super().closeEvent(event)

    def shutdown(self) -> None:
        self._closed = True
        self._disconnect_signals()
        self._retire_export()
        self.close()
