"""FB-009 card-native image overlay controller (presentation only)."""
from __future__ import annotations

from dataclasses import dataclass

from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.deferred_results import clear_result_display, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.overlay_image import load_preview
from spatial_protein_app.ui.overlay_render import compose_overlay, overlay_artifacts
from spatial_protein_app.ui.overlay_sources import TITLES, OverlaySourceRegistry, dataset_token
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow


@dataclass
class OverlayPresentation:
    figure: Figure
    parameters: dict
    source_key: str
    source_layer: object


class IntensitySlider(QSlider):
    """Deliberate drag/key changes only; scrolling through results cannot edit gain."""
    def wheelEvent(self, event):
        event.ignore()


class ImageOverlayPanel(QWidget):
    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner, parent=None, *, card_native=True):
        super().__init__(parent)
        self.task_runner = task_runner
        self.dataset = self.preview = self.result = self.task = None
        self._generation = 0
        self._loading_controls = False
        self._export_busy = False
        self.registry = OverlaySourceRegistry(self)
        self.registry.changed.connect(self._sources_changed)
        root = QVBoxLayout(self)
        self.parameters_box = QGroupBox(self)
        grid = ParameterGrid(self.parameters_box, native=card_native)
        image_row = QWidget(self.parameters_box)
        image_layout = QHBoxLayout(image_row)
        image_layout.setContentsMargins(0, 0, 0, 0)
        self.image_path = QLineEdit(image_row)
        self.image_path.setReadOnly(True)
        self.choose_image_button = QPushButton("选择图像…", image_row)
        image_layout.addWidget(self.image_path, 1)
        image_layout.addWidget(self.choose_image_button)
        self.source = QComboBox(self.parameters_box)
        self.source.setPlaceholderText("暂无已完成的空间分析（请先运行前序模块）")
        self.sublayer = QComboBox(self.parameters_box)
        self.registration = QComboBox(self.parameters_box)
        self.registration.addItem("按空间比例配准（1 像素 = X µm）", "physical")
        self.registration.addItem("自动对齐到分析区域边界（Bounding Box 适配）", "bbox")
        self.registration.setToolTip("BBox 仅按边界适配，不是自动特征配准；不估计旋转或组织边界。")
        self.pixel_size = self._spin(.0001, 1000, 1, 4)
        self.viewport = QComboBox(self.parameters_box)
        self.viewport.addItem("自动聚焦分析区域（局部放大）", "focus")
        self.viewport.addItem("显示完整底图（全局视野）", "full")
        self.alpha = self._spin(.1, 1, .75, 2)
        self.alpha.setSingleStep(.05)
        self.point_size = self._spin(.5, 500, 8, 1)
        self.point_size.setSuffix(" pt²")
        self.flip_y = QCheckBox("翻转底图 Y 轴", self.parameters_box)
        self.parameter_fields = [("叠加底图文件", image_row), ("选择叠加的分析功能", self.source),
            ("叠加子图层 / 蛋白 / 类型", self.sublayer), ("坐标配准方式", self.registration),
            ("像素比例 (µm/px)", self.pixel_size), ("视野显示范围", self.viewport),
            ("叠加图层透明度", self.alpha), ("细胞点尺寸", self.point_size), ("底图方向", self.flip_y)]
        grid.finish(self.parameter_fields)
        root.addWidget(self.parameters_box)
        self.channels_box = QGroupBox("底图通道与颜色强度控制", self)
        self.channels_layout = QVBoxLayout(self.channels_box)
        self.channel_controls = []
        self.channel_rows = []
        self.channels_box.hide()
        root.addWidget(self.channels_box)
        self.image_note = QLabel("支持 PNG/JPG/TIFF/BMP；多通道为显示伪彩，不改变原始测量。", self)
        self.image_note.setWordWrap(True)
        root.addWidget(self.image_note)
        actions = QHBoxLayout()
        self.run_button = QPushButton("Run", self)
        self.cancel_button, self.export_button = QPushButton("Cancel", self), QPushButton("Export", self)
        self.progress = QProgressBar(self)
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel(self._empty_prompt(), self)
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.results_tabs = ResultFlow(self)
        self.overlay_plot = ResponsiveFigureWidget(self.results_tabs)
        self.overlay_plot.setMinimumHeight(540)
        self.results_tabs.addTab(self.overlay_plot, "叠加映射结果")
        self.results_tabs.hide()
        root.addWidget(self.results_tabs)
        self.export_coordinator = ExportCoordinator(task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(self._export_state_changed)
        self.choose_image_button.clicked.connect(self.choose_image)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.source.currentIndexChanged.connect(self._source_selected)
        self.sublayer.currentIndexChanged.connect(self.invalidate)
        self.registration.currentIndexChanged.connect(self._registration_changed)
        for spin in (self.pixel_size, self.alpha, self.point_size):
            spin.valueChanged.connect(self.invalidate)
        self.viewport.currentIndexChanged.connect(self.invalidate)
        self.flip_y.toggled.connect(self.invalidate)
        self._sync()

    @staticmethod
    def _empty_prompt():
        return "请先在上方或「细胞-细胞分析」中完成至少一项空间分析，并导入叠加底图。"

    def _spin(self, minimum, maximum, value, decimals):
        control = QDoubleSpinBox(self.parameters_box)
        control.setDecimals(decimals)
        control.setRange(minimum, maximum)
        control.setValue(value)
        return control

    def set_dataset(self, dataset, *, reset_registry=True):
        self.cancel()
        self.dataset = dataset
        self.preview = None
        self.image_path.clear()
        self._hard_invalidate()
        if reset_registry:
            self.registry.set_dataset(dataset)
        self.pixel_size.setValue(float(dataset.metadata.get("pixel_size_um", 1)) if dataset else 1)
        self._clear_channels()
        self._sync()

    def choose_image(self):
        path, _filter = QFileDialog.getOpenFileName(self, "选择叠加底图", "", "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)")
        if path:
            self.load_image(path)

    def load_image(self, path):
        self.cancel()
        self._hard_invalidate()
        self.preview = None
        self.image_path.setText(str(path))
        self._clear_channels()
        generation, dataset = self._generation, self.dataset
        frozen_input = dataset_token(dataset)
        self.status.setText("正在读取有界底图预览，不会整张解码超大 TIFF…")
        def work(cancel, _progress):
            return generation, frozen_input, load_preview(path, dataset, cancel=cancel)
        # Connect before scheduling: a cached tiny PNG can complete before a
        # submit()-then-connect caller has subscribed to its result/finished.
        self.task = task = CancellableTask(work)
        task.signals.result.connect(self._image_ready)
        task.signals.error.connect(self._image_failed)
        task.signals.finished.connect(lambda: self._image_finished(task, generation))
        self.task_runner.pool.start(task)
        self._sync()

    def _image_ready(self, value):
        generation, frozen_input, preview = value
        if generation != self._generation or getattr(self, "_ui_disposed", False):
            return
        if frozen_input != dataset_token(self.dataset):
            self.status.setText("读取期间数据内容改变，底图预览已丢弃，请重新选择图像。")
            return
        self.preview = preview
        self._loading_controls = True
        try:
            scale = preview.metadata.get("recorded_pixel_size_um")
            if scale is not None:
                self.pixel_size.setValue(scale)
            default = next((i for i, name in enumerate(preview.names) if name.upper() == "DAPI"), 0)
            for i, (name, color) in enumerate(zip(preview.names, preview.colors, strict=True)):
                row = QWidget(self.channels_box)
                layout = QHBoxLayout(row)
                check = QCheckBox(name, row)
                check.setChecked(preview.rgb or i == default)
                swatch = QLabel("■", row)
                swatch.setStyleSheet(f"color:{color}; font-size:18px")
                slider = IntensitySlider(Qt.Orientation.Horizontal, row)
                slider.setRange(0, 200)
                slider.setValue(100)
                label = QLabel("100%", row)
                label.setMinimumWidth(46)
                layout.addWidget(swatch)
                layout.addWidget(check, 2)
                layout.addWidget(slider, 4)
                layout.addWidget(label)
                self.channels_layout.addWidget(row)
                self.channel_rows.append(row)
                self.channel_controls.append((check, slider, label))
                check.toggled.connect(self.invalidate)
                slider.valueChanged.connect(lambda value, label=label: label.setText(f"{value}%"))
                slider.valueChanged.connect(self.invalidate)
                if preview.rgb:
                    check.setEnabled(False)
            self.channels_box.show()
        finally:
            self._loading_controls = False
        p = preview.metadata
        scale_note = f"图像标称比例 {p['pixel_size_um_from_image']:.8g} µm/px；" if p.get("pixel_size_um_from_image") else ""
        policy = p.get("crop_policy", "")
        crop_note = ("裁剪记录与细胞坐标逐行一致，已读取对应 ROI" if policy.startswith("recorded ROI") else
                     "由 cells 全图坐标定位细胞占据范围（不是组织边界）" if policy.startswith("cells-derived") else
                     "无法核验全图定位，保留完整底图" if policy else "完整底图")
        self.image_note.setText(f"原图 {p['original_size_px'][0]}×{p['original_size_px'][1]}；预览 {p['preview_size_px'][0]}×"
            f"{p['preview_size_px'][1]}（采样步距 {p['preview_stride']} px）；读取区域 {preview.width}×{preview.height} px。{crop_note}。"
            + scale_note + "请核对当前像素比例；通道/强度修改后点击确认更新。放大不恢复已舍弃的底图像素。")
        self.status.setText("底图已就绪；选择已完成的分析功能后点击确认。")
        self._sync()

    def _image_failed(self, message, _traceback):
        if not getattr(self, "_ui_disposed", False):
            self.status.setText(f"底图读取失败：{message}")

    def _image_finished(self, task, generation):
        if generation != self._generation or getattr(self, "_ui_disposed", False):
            return
        if self.task is task:
            self.task = None
        self._sync()

    def _clear_channels(self):
        for check, slider, _label in self.channel_controls:
            check.toggled.disconnect(self.invalidate)
            slider.valueChanged.disconnect()
        for row in self.channel_rows:
            self.channels_layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        self.channel_controls.clear()
        self.channel_rows.clear()
        self.channels_box.hide()

    def cancel(self):
        was_loading = self.task is not None
        self._generation += 1
        retire_task(self.task)
        self.task = None
        if hasattr(self, "run_button"):
            self._sync()
            if was_loading:
                self.status.setText("底图读取已取消。")

    def _sources_changed(self, changed_key):
        if self.result is not None and (not changed_key or self.result.source_key == changed_key):
            self._hard_invalidate()
        selected = self.source.currentData()
        self.source.blockSignals(True)
        self.source.clear()
        for key in TITLES:
            if self.registry.entries.get(key):
                self.source.addItem(TITLES[key], key)
        self.source.setCurrentIndex(max(0, self.source.findData(selected)) if self.source.count() else -1)
        self.source.blockSignals(False)
        if changed_key and changed_key != selected and self.source.currentData() == selected:
            self._sync()
            return
        self._source_selected()
        if not self.source.count():
            self.status.setText(self._empty_prompt())

    def _source_selected(self, *_args):
        previous = self.sublayer.currentData()
        self.sublayer.blockSignals(True)
        self.sublayer.clear()
        for layer in self.registry.entries.get(self.source.currentData(), ()):
            self.sublayer.addItem(layer.title, layer.key)
        index = self.sublayer.findData(previous)
        self.sublayer.setCurrentIndex(max(0, index) if self.sublayer.count() else -1)
        self.sublayer.blockSignals(False)
        self.invalidate()

    def _registration_changed(self, *_args):
        self.pixel_size.setEnabled(self.registration.currentData() == "physical")
        self.invalidate()

    def invalidate(self, *_args):
        if self._loading_controls:
            return
        self.result = None
        clear_result_display(self)
        self.result_invalidated.emit()
        self._sync()

    def _hard_invalidate(self):
        reset_result_display(self)
        self.result = None
        self.results_tabs._show_timer.stop()
        self.results_tabs.hide()
        self.overlay_plot.canvas._draw_pending = False
        self.overlay_plot.canvas.figure.clear()
        self.overlay_plot.open_figure_button.set_figure_available(False)
        self.result_invalidated.emit()
        self._sync()

    def _selected_layer(self):
        return next((item for item in self.registry.entries.get(self.source.currentData(), ())
                     if item.key == self.sublayer.currentData()), None)

    def _export_state_changed(self, busy):
        # busy=True is emitted before ExportCoordinator assigns its task.
        self._export_busy = busy
        self._sync()

    def _sync(self):
        selected = any(check.isChecked() for check, _slider, _label in self.channel_controls)
        self.run_button.setEnabled(self.task is None and self.preview is not None and selected and self._selected_layer() is not None)
        self.cancel_button.setEnabled(self.task is not None)
        self.progress.setVisible(self.task is not None)
        self.export_button.setEnabled(self.result is not None and not self._export_busy)

    def run(self):
        key, layer = self.source.currentData(), self._selected_layer()
        if self.preview is None or layer is None or not self.registry.valid(key, layer):
            self._hard_invalidate()
            self.status.setText(self._empty_prompt())
            return
        if (not self.preview.path.is_file()
            or self.preview.path.stat().st_mtime_ns != self.preview.metadata["file_mtime_ns"]):
            self._hard_invalidate()
            self.status.setText("底图文件已改变，请重新导入并确认。")
            return
        enabled = [check.isChecked() for check, _slider, _label in self.channel_controls]
        if not any(enabled):
            self.status.setText("请至少勾选一个底图通道。")
            return
        config = {"registration": self.registration.currentData(), "pixel_size_um": self.pixel_size.value(),
                  "viewport": self.viewport.currentData(), "alpha": self.alpha.value(), "point_size": self.point_size.value(),
                  "flip_y": self.flip_y.isChecked(), "enabled": enabled,
                  "gains": [slider.value() / 100 for _check, slider, _label in self.channel_controls]}
        try:
            figure, metadata = compose_overlay(layer, key, self.preview, config)
            self.result = OverlayPresentation(figure, metadata, key, layer)
            self.overlay_plot.set_figure(figure)
            self.status.setText("叠加完成；仅合成已完成 Result，未重新运行前序分析。")
            self.result_ready.emit(self.result)
            self.results_tabs.show_result(self.result)
        except (ValueError, RuntimeError, OSError, TypeError) as error:
            self.status.setText(f"叠加失败：{error}")
        self._sync()

    def export_results(self):
        result = self.result
        if result is None or not self.registry.valid(result.source_key, result.source_layer):
            self._hard_invalidate()
            return
        path = self.preview.path
        if not path.is_file() or path.stat().st_mtime_ns != self.preview.metadata["file_mtime_ns"]:
            self._hard_invalidate()
            self.status.setText("底图文件已改变，请重新导入并确认。")
            return
        artifacts = overlay_artifacts(result.figure, result.parameters)
        self.export_coordinator.open(artifacts, default_prefix="image_overlay", default_folder=path.parent / "exports")
