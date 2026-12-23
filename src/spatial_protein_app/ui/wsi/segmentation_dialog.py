"""Module 3 floating panel, task lifetime and scoped result publication."""

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from shapely.geometry import box, mapping

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi.detections_table_dialog import CellDetectionsDialog
from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.wsi.extensions import AnnotationRecord
from spatial_protein_app.wsi.project_io import csv_literal
from spatial_protein_app.wsi.readers import SlideReader
from spatial_protein_app.wsi.segmentation import segment_roi
from spatial_protein_app.wsi.segmentation.instanseg_engine import cache_dir, device_status
from spatial_protein_app.wsi.segmentation.models import SegmentationConfig


def _preferred_nuclear_index(names: tuple[str, ...]) -> int:
    upper_names = [name.upper() for name in names]
    for i, upper in enumerate(upper_names):
        if "DAPI" in upper or "HOECHST" in upper:
            return i
    for i, upper in enumerate(upper_names):
        if "NUCLE" in upper:
            return i
    return 0


class SegmentationDialog(QDialog):
    def __init__(self, main):
        super().__init__(main, Qt.WindowType.Tool)
        self.main = main
        self.task = self.result = self.result_key = self.task_key = self.probe = self.export_task = None
        self.detections_dialog: CellDetectionsDialog | None = None
        self.thumbnail_reader_factory: Callable[[Path], SlideReader] | None = None
        self._membrane_checks: list[QCheckBox] = []
        self._membrane_customized = False
        self._syncing_channels = False
        self._last_slide_token = None
        self.setWindowTitle("模块三 · 细胞 / 核智能分割")
        self.setMinimumWidth(520)
        self.setStyleSheet(
            "QDialog {background:#222831;color:#eef2f7;}"
            "QLabel, QCheckBox, QGroupBox {color:#eef2f7;}"
            "QCheckBox:disabled, QLabel:disabled {color:#8590a0;}"
            "QGroupBox {border:1px solid #3c4654;border-radius:4px;margin-top:8px;padding-top:8px;}"
            "QGroupBox::title {subcontrol-origin:margin;left:8px;padding:0 4px;}"
            "QLineEdit, QComboBox, QDoubleSpinBox {"
            "background:#303946;color:#f2f5fa;border:1px solid #495668;border-radius:3px;padding:3px 6px;}"
            "QLineEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled {background:#262c35;color:#7e8896;border-color:#353d49;}"
            "QPushButton {background:#303946;color:#eef2f7;border:1px solid #4c596b;border-radius:4px;padding:5px 10px;}"
            "QPushButton:hover {background:#3d495a;}"
            "QPushButton:checked {background:#355d8c;border-color:#72a9f5;}"
            "QPushButton:disabled {background:#272d36;color:#7b8491;border-color:#363e4a;}"
            "QPushButton#primaryRunButton {background:#2563eb;border-color:#3b82f6;color:#ffffff;font-weight:600;}"
            "QPushButton#primaryRunButton:hover {background:#1d4ed8;}"
            "QPushButton#primaryRunButton:disabled {background:#2a3a58;color:#8fa1be;border-color:#36496b;}"
            "QProgressBar {background:#191e26;color:#eef2f7;border:1px solid #3c4654;border-radius:3px;text-align:center;min-height:16px;}"
            "QProgressBar::chunk {background:#2563eb;border-radius:2px;}"
        )
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        scope_row = QHBoxLayout()
        scope_row.setSpacing(6)
        self.scope = QLabel()
        self.scope.setWordWrap(True)
        self.refresh_scope_button = QPushButton("刷新选中", self)
        self.refresh_scope_button.setToolTip("重新读取当前选中的 ROI 标注或可见视野范围")
        self.refresh_scope_button.clicked.connect(self.update_scope)
        scope_row.addWidget(self.scope, 1)
        scope_row.addWidget(self.refresh_scope_button)
        layout.addLayout(scope_row)

        def combo(parent, items):
            widget = QComboBox(parent)
            for title, key in items:
                widget.addItem(title, key)
            return widget

        def spin(parent, minimum, maximum, value, suffix="", decimals=3):
            widget = QDoubleSpinBox(parent)
            widget.setRange(minimum, maximum)
            widget.setDecimals(decimals)
            widget.setValue(value)
            widget.setSuffix(suffix)
            return widget

        form = QFormLayout()
        self.engine = combo(self, [("InstanSeg · 深度学习", "instanseg"), ("传统分水岭", "traditional")])
        self.modality = combo(self, [("自动", "auto"), ("荧光", "fluorescence"), ("明场", "brightfield")])
        self.pixel = spin(self, 0.1, 2, 0.5, " µm/px")
        form.addRow("引擎", self.engine)
        form.addRow("图像模态", self.modality)
        form.addRow("工作像素尺度", self.pixel)
        layout.addLayout(form)
        self.pages = QStackedWidget()
        deep, traditional = QWidget(), QWidget()
        deep_layout = QVBoxLayout(deep)
        deep_layout.setContentsMargins(0, 0, 0, 0)
        deep_layout.setSpacing(6)
        df = QFormLayout()
        df.setSpacing(6)

        # TR-Seg aligned InstanSeg core controls
        self.deep_nucleus = QComboBox(deep)
        self.deep_nucleus.setToolTip("选择细胞核通道（荧光模式下自动优先选中 DAPI / Hoechst；明场模式下不可选）。")
        self.membrane_box = QWidget(deep)
        self.membrane_layout = QGridLayout(self.membrane_box)
        self.membrane_layout.setContentsMargins(0, 2, 0, 2)
        self.membrane_layout.setHorizontalSpacing(10)
        self.membrane_layout.setVerticalSpacing(4)
        self._membrane_tooltip = (
            "仅选中的细胞核通道 + 细胞膜/胞质通道会送入 InstanSeg 推理；"
            "最终单细胞测量表仍覆盖并输出全部原始通道。"
        )
        self.membrane_box.setToolTip(self._membrane_tooltip)
        self.min_cell_area = spin(deep, 0, 10000, 10.0, " µm²", decimals=1)
        self.min_cell_area.setSingleStep(1.0)
        self.max_cell_area = spin(deep, 0, 100000, 1600.0, " µm²", decimals=1)
        self.max_cell_area.setSingleStep(10.0)
        self.extra_expand_check = QCheckBox("额外的细胞轮廓扩展", deep)
        self.extra_expand_check.setChecked(False)
        self.extra_expand_check.setToolTip("勾选后在 InstanSeg 胞体分割基础上再进行无重叠物理距离外扩。")
        self.extra_expand_size = spin(deep, 0, 40, 0.0, " µm", decimals=1)
        self.extra_expand_size.setSingleStep(0.5)
        self.extra_expand_size.setEnabled(False)
        self.extra_expand_size.setToolTip("仅在勾选“额外的细胞轮廓扩展”时启用；未勾选时固定传 0.0 µm。")

        for title, field in (
            ("细胞核通道", self.deep_nucleus),
            ("细胞膜 / 胞质通道", self.membrane_box),
            ("最小细胞面积", self.min_cell_area),
            ("最大细胞面积", self.max_cell_area),
            ("", self.extra_expand_check),
            ("外扩大小", self.extra_expand_size),
        ):
            df.addRow(title, field)
        deep_layout.addLayout(df)

        # Collapsible model / device / tile / weights group (all legacy attribute names preserved)
        self.advanced_options = QPushButton("模型与运行参数 ▾", deep)
        self.advanced_options.setCheckable(True)
        self.advanced_options.setChecked(False)
        deep_layout.addWidget(self.advanced_options)
        self.advanced_box = QGroupBox("InstanSeg 模型与运行参数", deep)
        af = QFormLayout(self.advanced_box)
        self.model = combo(
            self.advanced_box,
            [
                ("自动", "auto"),
                ("荧光 · 核 + 胞体", "fluorescence_nuclei_and_cells"),
                ("明场 · 核", "brightfield_nuclei"),
            ],
        )
        self.device = combo(self.advanced_box, [("自动", "auto"), ("CUDA", "cuda"), ("CPU", "cpu")])
        self.hardware = QLabel("正在检测加速设备…", self.advanced_box)
        self.hardware.setWordWrap(True)
        self.tile = combo(self.advanced_box, [("512 × 512 · 重叠 64", 512), ("256 × 256 · 重叠 64", 256)])
        saved = self.main.preferences.value("module3-models", str(cache_dir()), type=str)
        self.weights = QLineEdit(saved, self.advanced_box)
        self.weights.setToolTip("填写可信 TorchScript 权重目录；可离线使用。")
        self.bright_expand = spin(self.advanced_box, 0, 40, 4, " µm")
        for title, field in (
            ("模型", self.model),
            ("设备", self.device),
            ("", self.hardware),
            ("滑窗", self.tile),
            ("明场胞体外扩", self.bright_expand),
            ("权重目录", self.weights),
        ):
            af.addRow(title, field)
        self.advanced_options.toggled.connect(self.advanced_box.setVisible)
        self.advanced_box.hide()
        deep_layout.addWidget(self.advanced_box)

        tf = QFormLayout(traditional)
        self.nucleus = QComboBox(traditional)
        self.threshold = spin(traditional, -1, 65535, -1)
        self.threshold.setSpecialValueText("自动 Otsu")
        self.nmin = spin(traditional, 0, 5000, 12, " µm²")
        self.nmax = spin(traditional, 0, 10000, 500, " µm²")
        self.sigma = spin(traditional, 0, 20, 0.8, " µm")
        self.expansion = spin(traditional, 0, 40, 4, " µm")
        for title, field in (
            ("核通道（荧光）", self.nucleus),
            ("背景扣除后阈值", self.threshold),
            ("最小核面积", self.nmin),
            ("最大核面积", self.nmax),
            ("平滑尺度", self.sigma),
            ("胞体外扩", self.expansion),
        ):
            tf.addRow(title, field)
        self.pages.addWidget(deep)
        self.pages.addWidget(traditional)
        self.engine.currentIndexChanged.connect(self.pages.setCurrentIndex)
        self.modality.currentIndexChanged.connect(self._update_instanseg_channel_controls)
        self.model.currentIndexChanged.connect(self._update_instanseg_channel_controls)
        self.deep_nucleus.currentIndexChanged.connect(self._on_deep_nucleus_changed)
        self.min_cell_area.valueChanged.connect(self._sync_min_cell_area)
        self.max_cell_area.valueChanged.connect(self._sync_max_cell_area)
        self.extra_expand_check.toggled.connect(self.extra_expand_size.setEnabled)
        layout.addWidget(self.pages)

        self.enable_ecm = QCheckBox("同步估算细胞间隙（ECM）与间质宽度")
        self.enable_ecm.setChecked(True)
        layout.addWidget(self.enable_ecm)
        self.ecm_options = QPushButton("ECM 参数 ▾")
        self.ecm_options.setCheckable(True)
        layout.addWidget(self.ecm_options)
        ecm = QGroupBox("光学间隙代理指标 · 非病理鉴定")
        ef = QFormLayout(ecm)
        self.ecm_mode = combo(ecm, [("组织内未占据间隙", "intercellular_gap"), ("指定通道辅助", "channel_assisted")])
        self.ecm_channel = QComboBox(ecm)
        self.ecm_cutoff = spin(ecm, -1, 65535, -1)
        self.ecm_cutoff.setSpecialValueText("自动 Otsu")
        self.ecm_min = spin(ecm, 0, 100000, 50, " µm²")
        self.ecm_annotation = QCheckBox("将有效 ECM 写入标注图层")
        self.ecm_annotation.setChecked(True)
        for title, field in (
            ("模式", self.ecm_mode),
            ("辅助通道", self.ecm_channel),
            ("原始通道阈值", self.ecm_cutoff),
            ("最小间隙面积", self.ecm_min),
            ("", self.ecm_annotation),
        ):
            ef.addRow(title, field)
        self.ecm_mode.currentIndexChanged.connect(lambda i: self.ecm_channel.setEnabled(i == 1))
        self.ecm_mode.currentIndexChanged.connect(lambda i: self.ecm_cutoff.setEnabled(i == 1))
        self.ecm_channel.setEnabled(False)
        self.ecm_cutoff.setEnabled(False)
        self.ecm_options.toggled.connect(ecm.setVisible)
        self.enable_ecm.toggled.connect(ecm.setEnabled)
        ecm.hide()
        layout.addWidget(ecm)
        self.bar = QProgressBar()
        self.status = QLabel("等待分割。")
        self.status.setWordWrap(True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        for field in (self.status, self.bar, self.summary):
            field.setTextFormat(Qt.TextFormat.PlainText) if isinstance(field, QLabel) else None
            layout.addWidget(field)
        actions = QHBoxLayout()
        self.run_button = QPushButton("运行分割")
        self.run_button.setObjectName("primaryRunButton")
        self.cancel_button = QPushButton("取消")
        self.run_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel_job)
        actions.addWidget(self.run_button)
        actions.addWidget(self.cancel_button)
        layout.addLayout(actions)
        result_actions = QHBoxLayout()
        self.table_button = QPushButton("单细胞测量预览表")
        self.table_button.setToolTip("查看虚拟化单细胞测量表与细胞缩略图，支持列过滤、导出及双击画布定位")
        self.analysis_button = QPushButton("打开五、六空间分析")
        self.table_button.clicked.connect(self.open_detections_table)
        self.analysis_button.clicked.connect(self.open_analysis)
        result_actions.addWidget(self.table_button)
        result_actions.addWidget(self.analysis_button)
        layout.addLayout(result_actions)
        self.csv_button = QPushButton("导出单细胞特征 CSV")
        self.geo_button = QPushButton("导出细胞轮廓 GeoJSON")
        self.csv_button.clicked.connect(lambda: self.export(False))
        self.geo_button.clicked.connect(lambda: self.export(True))
        exports = QHBoxLayout()
        exports.addWidget(self.csv_button)
        exports.addWidget(self.geo_button)
        layout.addLayout(exports)
        install_wheel_guard(self)
        self._channels = None
        self.update_scope()

    @property
    def membrane_checks(self) -> tuple[QCheckBox, ...]:
        return tuple(self._membrane_checks)

    def _is_brightfield(self) -> bool:
        mod = self.modality.currentData()
        model = self.model.currentData()
        if mod == "brightfield" or model == "brightfield_nuclei":
            return True
        if mod == "fluorescence" or model == "fluorescence_nuclei_and_cells":
            return False
        reader = self.main.reader
        return bool(reader is not None and reader.info.composite)

    def _sync_min_cell_area(self, value: float) -> None:
        if value > self.max_cell_area.value():
            self.max_cell_area.blockSignals(True)
            self.max_cell_area.setValue(value)
            self.max_cell_area.blockSignals(False)

    def _sync_max_cell_area(self, value: float) -> None:
        if value < self.min_cell_area.value():
            self.min_cell_area.blockSignals(True)
            self.min_cell_area.setValue(value)
            self.min_cell_area.blockSignals(False)

    def _rebuild_membrane_checks(self, names: tuple[str, ...], nuclear_index: int) -> None:
        while self.membrane_layout.count():
            item = self.membrane_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._membrane_checks = []
        if not names:
            hint = QLabel("未加载切片通道", self.membrane_box)
            hint.setStyleSheet("color:#8b95a5;")
            self.membrane_layout.addWidget(hint, 0, 0)
            return
        cols = 3 if len(names) > 4 else max(1, len(names))
        for i, name in enumerate(names):
            cb = QCheckBox(name, self.membrane_box)
            cb.setChecked(i != nuclear_index)
            cb.setToolTip(self._membrane_tooltip)
            cb.toggled.connect(self._on_membrane_toggled)
            self.membrane_layout.addWidget(cb, i // cols, i % cols)
            self._membrane_checks.append(cb)

    def _on_membrane_toggled(self, _checked: bool) -> None:
        if not self._syncing_channels:
            self._membrane_customized = True

    def _on_deep_nucleus_changed(self, _index: int) -> None:
        if self._syncing_channels or not self._membrane_checks:
            return
        nuc_idx = self.deep_nucleus.currentData()
        self._syncing_channels = True
        try:
            if not self._membrane_customized:
                for i, cb in enumerate(self._membrane_checks):
                    cb.setChecked(i != nuc_idx)
            elif nuc_idx is not None and 0 <= nuc_idx < len(self._membrane_checks):
                self._membrane_checks[nuc_idx].setChecked(False)
        finally:
            self._syncing_channels = False

    def _update_instanseg_channel_controls(self, *_args) -> None:
        bright = self._is_brightfield()
        has_channels = bool(self._channels)
        enabled = has_channels and not bright
        self.deep_nucleus.setEnabled(enabled)
        self.membrane_box.setEnabled(enabled)
        for cb in self._membrane_checks:
            cb.setEnabled(enabled)

    def check_device(self):
        if self.probe is not None or self.hardware.text() != "正在检测加速设备…":
            return
        task = CancellableTask(lambda _cancel, _progress: device_status())
        self.probe = task
        task.signals.result.connect(self.hardware.setText)
        task.signals.error.connect(lambda msg, _trace: self.hardware.setText(msg))
        task.signals.finished.connect(lambda: setattr(self, "probe", None))
        self.main.runner.pool.start(task)

    def key(self):
        m = self.main
        r = m.annotation_state.active_roi
        tumor = tuple(
            (item.annotation_id, item.name, item.geometry.wkb)
            for item in m.annotation_state.records.values()
            if item.role == "Tumor" and item.area_um2 > 0 and item.drawn
        )
        return m.slide_token, m.view.coordinates, (r.annotation_id, r.name, r.geometry.wkb) if r else None, tumor

    def current(self):
        return self.result if self.result is not None and self.result_key == self.key() else None

    def update_scope(self):
        slide_changed = self._last_slide_token is not None and self._last_slide_token != self.main.slide_token
        self._last_slide_token = self.main.slide_token
        invalidated = self.result is not None and self.current() is None
        if invalidated:
            self.result = self.result_key = None
            self.summary.clear()
        if slide_changed and self.detections_dialog is not None:
            self.detections_dialog.clear_result()
            self.detections_dialog.close()
        elif invalidated and self.detections_dialog is not None:
            self.detections_dialog.clear_result()
        if self.task is not None and self.task_key != self.key():
            self.task.cancel()
            self.status.setText("切片或分析区已变更，正在取消旧任务…")
        reader, roi = self.main.reader, self.main.annotation_state.active_roi
        names = tuple(reader.info.channels) if reader else ()
        if reader and reader.info.composite and len(names) == 4:
            names = names[:3]
        if names != self._channels:
            self._channels = names
            self._syncing_channels = True
            self._membrane_customized = False
            try:
                self.nucleus.clear()
                self.nucleus.addItem("自动优先 DAPI / Hoechst", None)
                self.deep_nucleus.clear()
                self.ecm_channel.clear()
                for i, name in enumerate(names):
                    self.nucleus.addItem(name, i)
                    self.deep_nucleus.addItem(name, i)
                    self.ecm_channel.addItem(name, i)
                default_nuc = _preferred_nuclear_index(names) if names else 0
                if names:
                    self.deep_nucleus.setCurrentIndex(default_nuc)
                self._rebuild_membrane_checks(names, default_nuc)
            finally:
                self._syncing_channels = False
        self._update_instanseg_channel_controls()
        ready = reader is not None and self.main.view.coordinates.calibrated
        self.scope.setText(
            f"🟡 当前分割区域：{roi.name}（{roi.area_um2/1e6:.3f} mm²）"
            if roi and ready
            else "未锁定 ROI：将使用运行时的可见视野（已校准微米范围）。"
            if ready
            else "请先打开已校准的主切片。"
        )
        self.run_button.setEnabled(ready and self.task is None)
        self.cancel_button.setEnabled(self.task is not None)
        usable = self.current() is not None and self.task is None
        self.table_button.setEnabled(usable)
        self.analysis_button.setEnabled(usable)
        self.csv_button.setEnabled(usable and self.export_task is None)
        self.geo_button.setEnabled(usable and self.export_task is None)
        return invalidated

    def config(self):
        is_instanseg = self.engine.currentData() == "instanseg"
        bright = self._is_brightfield()
        if is_instanseg:
            nuc_index = None if (bright or not self._channels) else self.deep_nucleus.currentData()
            membrane_indices = (
                None
                if (bright or not self._membrane_checks)
                else tuple(i for i, cb in enumerate(self._membrane_checks) if cb.isChecked())
            )
            min_cell_area = self.min_cell_area.value()
            max_cell_area = self.max_cell_area.value()
            extra_expand = self.extra_expand_size.value() if self.extra_expand_check.isChecked() else 0.0
        else:
            nuc_index = self.nucleus.currentData()
            membrane_indices = None
            min_cell_area = None
            max_cell_area = None
            extra_expand = 0.0
        return SegmentationConfig(
            engine=self.engine.currentData(),
            modality=self.modality.currentData(),
            device=self.device.currentData(),
            nuclear_channel_index=nuc_index,
            intensity_threshold=None if self.threshold.value() < 0 else self.threshold.value(),
            min_nucleus_area_um2=self.nmin.value(),
            max_nucleus_area_um2=self.nmax.value(),
            gaussian_sigma_um=self.sigma.value(),
            cell_expansion_um=self.expansion.value(),
            model_name=self.model.currentData(),
            target_pixel_size_um=self.pixel.value(),
            tile_size=self.tile.currentData(),
            brightfield_cell_expansion_um=self.bright_expand.value(),
            enable_ecm=self.enable_ecm.isChecked(),
            ecm_mode=self.ecm_mode.currentData(),
            ecm_channel_index=self.ecm_channel.currentData(),
            ecm_channel_threshold=None if self.ecm_cutoff.value() < 0 else self.ecm_cutoff.value(),
            min_ecm_region_area_um2=self.ecm_min.value(),
            add_ecm_to_annotations=self.ecm_annotation.isChecked(),
            membrane_channel_indices=membrane_indices,
            min_cell_area_um2=min_cell_area,
            max_cell_area_um2=max_cell_area,
            extra_cell_expansion_um=extra_expand,
        )

    def start(self):
        m = self.main
        reader,co = m.reader,m.view.coordinates
        if self.task is not None or reader is None or not co.calibrated:
            return
        try:
            config = self.config()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        roi = m.annotation_state.active_roi
        if roi is None:
            rect = m.view.mapToScene(m.view.viewport().rect()).boundingRect().intersected(m.view.base_rect)
            if rect.isEmpty():
                self.status.setText("当前视野没有切片像素。")
                return
            geom = box(*co.pixel_to_um(rect.left(),rect.top()),*co.pixel_to_um(rect.right(),rect.bottom()))
            roi = AnnotationRecord("module3-viewport","运行时可见视野","Custom",geom,"#FFDE60")
        bounds = tuple(m.annotation_state.records.values())
        directory = Path(self.weights.text().strip()).expanduser() if self.weights.text().strip() else cache_dir()
        m.preferences.setValue("module3-models",str(directory))
        self.task_key = key = self.key()
        if self.detections_dialog is not None:
            self.detections_dialog.clear_result()
        task = CancellableTask(lambda cancel,progress: segment_roi(reader,co,roi,config,bounds,cancel=cancel,
                                                                     progress=progress,model_dir=directory))
        self.task = task
        self.bar.setValue(0)
        self.status.setText("正在读取 ROI…")
        self.update_scope()

        def current():
            return self.task is task and key == self.key() and not m.closing and not task.cancel_event.is_set()

        def progress(percent,message):
            if current():
                self.bar.setValue(percent)
                self.status.setText(message)

        def result(payload):
            if not current():
                return
            self.result,self.result_key = payload,key
            m.roi_suspended = False
            m.marker_scope = None
            m.roi_extractor.cancel(notify=False)
            m.layer_controller.cell_mode = "outline"
            m.layer_controller.ensure_dataset_layers()
            m.layer_controller.stack.set("cells",visible=True)
            m.layer_controller.display("cells")
            m.layer_controller.discard_heat()
            m.pushed = None
            ecm_region = payload.dataset.get_region("ecm")
            if config.add_ecm_to_annotations and ecm_region is not None:
                m.annotation_state.add_segmentation_ecm(roi,ecm_region.geometry)
            m.refresh_dataset()
            m._sync_analysis_scope(force=True)
            self.bar.setValue(100)
            self.show_summary(payload)
            if self.detections_dialog is not None and self.detections_dialog.isVisible():
                slide_name = m.reader.path.name if m.reader is not None else ""
                self.detections_dialog.set_result(payload, slide_name=slide_name)

        def finished():
            if self.task is task:
                self.task = self.task_key = None
                if task.cancel_event.is_set():
                    self.status.setText("分割已取消或分析区已变更；未应用旧结果。")
                self.update_scope()

        task.signals.progress.connect(progress)
        task.signals.result.connect(result)
        task.signals.error.connect(lambda message,_trace: self.status.setText(message) if current() else None)
        task.signals.finished.connect(finished)
        m.runner.pool.start(task)

    def show_summary(self,payload):
        s,ecm,frame = payload.summary,payload.ecm,payload.dataset.frame
        text = f"{s['cell_count']:,} 个细胞 · {s['engine']} / {s['device'].upper()} · {s['elapsed_ms']/1000:.2f} s"
        if len(frame):
            text += f"\n平均核 / 胞面积：{frame.NucleusArea_um2.mean():.2f} / {frame.CellArea_um2.mean():.2f} µm²"
        inf_ch = s.get("inference_channels")
        raw_ch = s.get("raw_channels")
        if inf_ch and raw_ch and list(inf_ch) != list(raw_ch):
            text += f"\n推理通道：{' + '.join(inf_ch)}（测量仍覆盖全部 {len(raw_ch)} 通道）"
        filtered = s.get("filtered_by_area_count")
        if filtered:
            text += f"\n面积上下限过滤：{filtered:,} 个细胞"
        if ecm is not None:
            text += f"\nECM 间隙：{ecm.ecm_area_um2:,.1f} µm²（有效组织的 {ecm.ecm_area_fraction:.2%}）"
            text += (f"\n间质宽度（µm）：平均 {ecm.mean_width_um:.2f} / 中位 {ecm.median_width_um:.2f} / P90 {ecm.p90_width_um:.2f}"
                     if ecm.width_samples_um.size else "\n间质宽度：—（无有效骨架）")
        if s["warnings"]:
            text += "\n"+"\n".join(s["warnings"])
        self.summary.setText(text)
        self.status.setText("已应用本次分割。间隙与表型仅供研究，不作病理鉴定。")

    def cancel_job(self):
        if self.task is not None:
            self.task.cancel()
            self.status.setText("取消中；等待当前瓦片或库调用结束…")

    def open_detections_table(self):
        result = self.current()
        if result is None or self.task is not None:
            return
        slide_name = self.main.reader.path.name if self.main.reader is not None else ""
        if self.detections_dialog is None:
            self.detections_dialog = CellDetectionsDialog(
                self.main,
                result,
                slide_name=slide_name,
                reader_factory=self.thumbnail_reader_factory,
            )
        else:
            if self.thumbnail_reader_factory is not None:
                self.detections_dialog.reader_factory = self.thumbnail_reader_factory
            self.detections_dialog.set_result(result, slide_name=slide_name)
        self.detections_dialog.show()
        self.detections_dialog.raise_()
        self.detections_dialog.activateWindow()

    def refresh_detections_thumbnails(self):
        if self.detections_dialog is not None:
            self.detections_dialog.invalidate_thumbnails()

    def open_analysis(self):
        if self.current() is not None and self.task is None:
            self.main.roi_suspended = False
            self.main.marker_scope = None
            self.main.open_analysis()

    def export(self, contours):
        result = self.current()
        if result is None or self.task is not None or self.export_task is not None:
            return
        suffix = ".geojson" if contours else ".csv"
        name,_ = QFileDialog.getSaveFileName(self,"导出模块三结果","",f"结果 (*{suffix})")
        if not name:
            return
        path = Path(name)
        if path.suffix.casefold() != suffix:
            path = path.with_name(path.name + suffix)
            if path.exists():
                self.status.setText("目标文件已存在，请在保存对话框中明确选择后覆盖。")
                return

        def write(cancel,_progress):
            frame = result.dataset.frame
            with NamedTemporaryFile(dir=path.parent,suffix=".part",delete=False) as temp:
                pending = Path(temp.name)
            try:
                if not contours:
                    safe = frame.copy()
                    for col in ("CellID","SampleID","ROI","CellType"):
                        safe[col] = safe[col].map(csv_literal)
                    safe.to_csv(pending,index=False,encoding="utf-8-sig")
                else:
                    with pending.open("w",encoding="utf-8") as stream:
                        stream.write('{"type":"FeatureCollection","coordinate_units":"µm","features":[')
                        comma = ""
                        shapes = (("nucleus",result.layer_data.nucleus_polygons_um),("cell",result.layer_data.cell_polygons_um))
                        for kind,polygons in shapes:
                            for cell_id,geom in zip(frame.CellID,polygons or (),strict=True):
                                if cancel.is_set():
                                    raise InterruptedError("轮廓导出已取消。")
                                stream.write(comma)
                                json.dump({"type":"Feature","geometry":mapping(geom),
                                           "properties":{"CellID":cell_id,"compartment":kind}},stream,ensure_ascii=False)
                                comma = ","
                        stream.write("]}")
                if cancel.is_set():
                    raise InterruptedError("导出已取消。")
                pending.replace(path)
                return path
            finally:
                pending.unlink(missing_ok=True)

        task = CancellableTask(write)
        self.export_task = task
        self.update_scope()
        task.signals.result.connect(lambda p:self.status.setText(f"已导出：{p.name}"))
        task.signals.error.connect(lambda msg,_trace:self.status.setText(msg))
        def finished():
            if self.export_task is task:
                self.export_task = None
                self.update_scope()
        task.signals.finished.connect(finished)
        self.main.runner.pool.start(task)

    def shutdown(self):
        if self.detections_dialog is not None:
            self.detections_dialog.shutdown()
            self.detections_dialog = None
        for task in (self.task,self.probe,self.export_task):
            retire_task(task)
        self.task = self.result = self.result_key = self.probe = self.export_task = None
