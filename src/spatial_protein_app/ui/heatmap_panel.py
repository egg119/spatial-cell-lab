"""Run-on-demand protein expression point/grid panel."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from threading import Event

from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.heatmap import (
    ExpressionPlotResult,
    GridAggregationResult,
    aggregate_expression_grid,
    build_expression_plot,
    create_point_expression_data,
    smooth_expression_grid,
)
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.services.export_artifact_providers import expression_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.deferred_results import clear_result_display, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.figure_viewer import OpenFigureButton
from spatial_protein_app.ui.widgets.figure_canvas import ManagedFigureCanvas
from spatial_protein_app.ui.widgets.figure_gallery import FigureGallery
from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid

LOGGER = logging.getLogger("spatial_protein_app.ui.heatmap")
NO_EXPRESSION_MESSAGE = (
    "当前导入的数据表（如仅含坐标与 CellType 分类的表）未包含任何蛋白表达强度数值列，因此无法选择目的蛋白。"
    "如需进行蛋白表达可视化，请在导出单细胞数据时包含各蛋白通道的强度数值列"
    "（并在导入向导的 Expression / marker features 中勾选）。"
)


class HeatmapPanel(QWidget):
    """Parameter-driven expression visualisation that performs computation only on Run."""

    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.card_native = card_native
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.task: CancellableTask | None = None
        self._dataset_generation = 0
        self.grid: GridAggregationResult | None = None
        self.smoothed_grid: GridAggregationResult | None = None
        self.plot: ExpressionPlotResult | None = None
        self._canvas_refresh_timer = QTimer(self)
        self._canvas_refresh_timer.setSingleShot(True)
        self._canvas_refresh_timer.setInterval(100)
        self._canvas_refresh_timer.timeout.connect(self._refresh_canvas_layout)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(self)
        self.parameter_container = QWidget()
        form = ParameterGrid(self.parameter_container, native=True) if card_native else QFormLayout(self.parameter_container)
        self.sample_box = QComboBox()
        self.protein_box = QComboBox()
        self.mode_box = QComboBox()
        self.mode_box.addItems(["points", "grid"])
        self.aggregate_box = QComboBox()
        self.aggregate_box.addItems(["mean", "median", "sum", "max"])
        self.bin_spin = QDoubleSpinBox()
        self.bin_spin.setRange(0.001, 1_000_000)
        self.bin_spin.setValue(25.0)
        self.bin_spin.setSuffix(" coordinate units")
        self.log_box = QCheckBox("log1p")
        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.0, 100.0)
        self.smooth_spin.setValue(0.0)
        self.percentile_box = QCheckBox("Use 1–99% display clipping")
        self.percentile_box.setChecked(False)
        self.invert_y_box = QCheckBox("Invert Y axis")
        self.aspect_box = QCheckBox("Equal aspect")
        self.aspect_box.setChecked(True)
        form.addRow("Sample", self.sample_box)
        form.addRow("Protein expression", self.protein_box)
        form.addRow("Mode", self.mode_box)
        form.addRow("Grid aggregation", self.aggregate_box)
        form.addRow("Grid bin size", self.bin_spin)
        form.addRow("Transform", self.log_box)
        form.addRow("Gaussian sigma (0=off)", self.smooth_spin)
        form.addRow("Display", self.percentile_box)
        form.addRow("Axes", self.invert_y_box)
        form.addRow("", self.aspect_box)
        if card_native:
            self.protein_selection = PopulationMultiSelect(self.parameter_container, selection_label="蛋白表达")
            form.finish([("选择蛋白表达", self.protein_selection), ("样本", self.sample_box),
                ("显示模式", self.mode_box), ("网格聚合方式", self.aggregate_box), ("网格边长", self.bin_spin),
                ("log1p 变换", self.log_box), ("Gaussian 平滑 σ（0关闭）", self.smooth_spin),
                ("1–99% 显示裁切", self.percentile_box), ("Y 轴反向", self.invert_y_box), ("等比例坐标", self.aspect_box)])
        layout.addWidget(self.parameter_container)
        controls = QHBoxLayout()
        self.run_button = QPushButton("Run protein heatmap")
        self.cancel_button = QPushButton("Cancel")
        self.export_button = QPushButton("Export...")
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export)
        controls.addWidget(self.run_button)
        controls.addWidget(self.cancel_button)
        controls.addWidget(self.export_button)
        layout.addLayout(controls)
        self.status = QLabel("Import data to enable protein expression visualisation.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.export_coordinator = ExportCoordinator(task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(
            lambda busy: self.export_button.setEnabled(not busy and self.plot is not None)
        )
        self.canvas = ManagedFigureCanvas(parent=self)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.updateGeometry()
        figure_actions = QHBoxLayout()
        self.open_figure_button = OpenFigureButton(self.canvas, self)
        figure_actions.addWidget(self.open_figure_button)
        figure_actions.addStretch(1)
        layout.addLayout(figure_actions)
        layout.addWidget(self.canvas, 1)
        layout.setStretch(layout.count() - 1, 1)
        if card_native:
            self.enable_multi_protein()

    def enable_multi_protein(self) -> None:
        """Multiple existing expression analyses; no combined protein score."""
        if not hasattr(self, "protein_selection"):
            self.protein_selection = PopulationMultiSelect(self.parameter_container, selection_label="蛋白表达")
        self.expression_results = {}
        self.expression_gallery = FigureGallery(self)
        self.layout().addWidget(self.expression_gallery)
        self.canvas.hide()
        self.open_figure_button.hide()
        self.protein_box.hide()
        self.protein_selection.itemChanged.connect(self._invalidate_selection)
        for widget in (self.sample_box, self.mode_box, self.aggregate_box):
            widget.currentIndexChanged.connect(self._invalidate_selection)
        for widget in (self.bin_spin, self.smooth_spin):
            widget.valueChanged.connect(self._invalidate_selection)
        for widget in (self.log_box, self.percentile_box, self.invert_y_box, self.aspect_box):
            widget.toggled.connect(self._invalidate_selection)

    def selected_expression_columns(self) -> tuple[str, ...]:
        if not hasattr(self, "protein_selection"):
            value = self.protein_box.currentData()
            return (str(value),) if value else ()
        return tuple(str(self.protein_selection.item(i).data(Qt.ItemDataRole.UserRole))
                     for i in range(self.protein_selection.count())
                     if self.protein_selection.item(i).checkState() == Qt.CheckState.Checked)

    def _invalidate_selection(self, *_args) -> None:
        self._dataset_generation += 1
        if self.task is not None:
            self.task.cancel()
        self.task = None
        self.expression_results = {}
        self.plot = self.grid = self.smoothed_grid = None
        if clear_result_display(self):
            self.expression_gallery.clear()
        self.export_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        has_expression = self.dataset is not None and bool(self.dataset.expression_columns)
        self.run_button.setEnabled(has_expression)
        self.status.setText("参数或蛋白选择已改变，旧结果及导出已失效。" if has_expression else NO_EXPRESSION_MESSAGE)
        self.result_invalidated.emit()

    def set_dataset(self, dataset: SpatialDataset) -> None:
        """Populate user-editable controls from the imported mapping without auto-running analysis."""

        reset_result_display(self)

        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._dataset_generation += 1
        self.dataset = dataset
        self.grid = None
        self.smoothed_grid = None
        self.plot = None
        self.canvas.figure.clear()
        self.canvas.draw_idle()
        self.open_figure_button.set_figure_available(False)
        self.export_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        unit_label = "coordinate units" if dataset.coordinate_unit.casefold() == "unknown" else dataset.coordinate_unit
        self.bin_spin.setSuffix(f" {unit_label}")
        self.sample_box.clear()
        self.sample_box.addItem("All selected samples", None)
        for sample in dataset.sample_values():
            self.sample_box.addItem(sample, sample)
        self.protein_box.clear()
        self.protein_box.setPlaceholderText("未包含蛋白表达强度数值列")
        self.protein_box.setToolTip(NO_EXPRESSION_MESSAGE if not dataset.expression_columns else "选择蛋白表达列")
        for label, column in dataset.expression_columns.items():
            self.protein_box.addItem(label, column)
        self.protein_box.setCurrentIndex(0 if self.protein_box.count() else -1)
        if hasattr(self, "protein_selection"):
            self._invalidate_selection()
            self.protein_selection.blockSignals(True)
            self.protein_selection.begin_update()
            self.protein_selection.clear()
            for index, (label, column) in enumerate(dataset.expression_columns.items()):
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, column)
                item.setCheckState(Qt.CheckState.Checked if index == 0 else Qt.CheckState.Unchecked)
                self.protein_selection.addItem(item)
            self.protein_selection.end_update()
            self.protein_selection.blockSignals(False)
            self.protein_selection.empty_tag.setText("未包含蛋白表达强度数值列" if not dataset.expression_columns else "请选择蛋白")
            self.protein_selection.setToolTip(NO_EXPRESSION_MESSAGE if not dataset.expression_columns else "选择蛋白表达列")
            self.protein_selection.setEnabled(bool(dataset.expression_columns))
        self.run_button.setEnabled(bool(dataset.expression_columns))
        self.status.setText("Choose parameters, then click Run protein heatmap." if dataset.expression_columns else NO_EXPRESSION_MESSAGE)

    def run(self) -> None:
        """Submit expression computation to a QRunnable and keep Qt widgets on the main thread."""

        columns = self.selected_expression_columns()
        if self.dataset is None or not columns:
            self.status.setText("Import data and choose a protein expression column first.")
            return
        dataset = replace(self.dataset, frame=self.dataset.frame.copy(deep=True))
        generation = self._dataset_generation
        expression_column = columns[0]
        multi = hasattr(self, "protein_selection")
        if multi:
            from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
            self._run_input_token = input_token(self.dataset)
        sample = self.sample_box.currentData()
        mode = self.mode_box.currentText()
        aggregation = self.aggregate_box.currentText()
        bin_size = self.bin_spin.value()
        log1p = self.log_box.isChecked()
        sigma = self.smooth_spin.value()
        percentile = (1.0, 99.0) if self.percentile_box.isChecked() else None
        invert_y = self.invert_y_box.isChecked()
        equal_aspect = self.aspect_box.isChecked()
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.status.setText("Running expression analysis…")

        def compute_one(
            cancel: Event, progress: Callable[[int, str], None]
        ) -> tuple[GridAggregationResult | None, GridAggregationResult | None, ExpressionPlotResult, int, int, bool]:
            progress(10, "Filtering expression values")
            points = create_point_expression_data(
                dataset,
                x_column=dataset.x_column,
                y_column=dataset.y_column,
                expression_column=expression_column,
                sample_ids=[sample] if isinstance(sample, str) else None,
                log1p=log1p,
            )
            if cancel.is_set():
                return None, None, build_expression_plot(points, mode="points"), len(points.frame), points.missing_count, False
            progress(45, "Aggregating spatial grid")
            grid = None
            smoothed_grid = None
            plot_input = points
            if mode == "grid":
                grid = aggregate_expression_grid(points, aggregation=aggregation, bin_size=bin_size)
                smoothed_grid = smooth_expression_grid(grid, sigma) if sigma > 0 else None
                plot_input = smoothed_grid or grid
            progress(80, "Rendering figure")
            plot = build_expression_plot(
                plot_input,
                mode=mode,
                percentile_clip=percentile,
                invert_y=invert_y,
                equal_aspect=equal_aspect,
                coordinate_unit=dataset.coordinate_unit,
            )
            progress(100, "Complete")
            # Preserve input selection/transform metadata for point-only exports too.
            plot.parameters.update({**points.parameters, **plot.parameters})
            return grid, smoothed_grid, plot, len(points.frame), points.missing_count, points.frame["_expression_value"].nunique() == 1

        def work(cancel, progress):
            nonlocal expression_column
            if not multi:
                return compute_one(cancel, progress)
            outputs = {}
            for index, column in enumerate(columns):
                if cancel.is_set():
                    return None
                expression_column = column
                output = compute_one(cancel, lambda value, message, part=index: progress(int((part * 100 + value) / len(columns)), message))
                if cancel.is_set():
                    return None
                outputs[column] = output
            return outputs

        pool = getattr(self.task_runner, "pool", None)
        task = CancellableTask(work) if pool is not None else self.task_runner.submit(work)
        self.task = task

        def is_current() -> bool:
            return generation == self._dataset_generation and self.task is task

        task.signals.result.connect(lambda value: self._complete(value) if is_current() else None)
        task.signals.error.connect(lambda message, traceback: self._error(message, traceback) if is_current() else None)
        task.signals.cancelled.connect(
            lambda: self.status.setText("Expression analysis cancelled.") if is_current() else None
        )
        task.signals.finished.connect(lambda: self._finished() if is_current() else None)
        task.signals.progress.connect(lambda _value, message: self.status.setText(message) if is_current() else None)
        if pool is not None:
            pool.start(task)

    def cancel(self) -> None:
        """Request cooperative cancellation of the active expression task."""

        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; current numerical operation will finish safely.")

    def export(self) -> None:
        """Open the shared selective Export Results dialog."""

        if self.dataset is None or self.plot is None:
            return
        if hasattr(self, "protein_selection"):
            from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
            if input_token(self.dataset) != self._run_input_token:
                self._invalidate_selection()
                return
        if len(getattr(self, "expression_results", {})) > 1:
            from spatial_protein_app.services.selection_exports import namespace_artifacts
            artifacts = []
            for index, (column, value) in enumerate(self.expression_results.items()):
                grid, smoothed, plot, *_ = value
                artifacts.extend(namespace_artifacts(expression_export_artifacts(grid, plot.figure,
                    plot.parameters | {"coordinate_unit": self.dataset.coordinate_unit}, smoothed_grid=smoothed),
                    f"protein_{index + 1:02d}", column))
            self.export_coordinator.open(artifacts, default_prefix=timestamped_stem("selected_samples", "expression_heatmap"),
                default_folder=Path(self.dataset.source_path).parent / "exports")
            return
        artifacts = expression_export_artifacts(
            self.grid,
            self.plot.figure,
            {
                **(self.grid.parameters if self.grid is not None else {}),
                **self.plot.parameters,
                "coordinate_unit": self.plot.parameters.get("coordinate_unit", self.dataset.coordinate_unit),
            },
            smoothed_grid=self.smoothed_grid,
        )
        sample = "-".join(str(value) for value in self.plot.parameters.get("sample_ids", [])) or "all_samples"
        self.export_coordinator.open(
            artifacts,
            default_prefix=timestamped_stem(sample, "expression_heatmap"),
            default_folder=Path(self.dataset.source_path).parent / "exports",
        )

    def _complete(self, value: object) -> None:
        if value is None:
            return
        if hasattr(self, "protein_selection"):
            from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
            if input_token(self.dataset) != self._run_input_token:
                self._invalidate_selection()
                self.status.setText("数据内容已改变，晚到的结果已丢弃，请重新确认运行。")
                return
        if isinstance(value, dict):
            self.expression_results = value
            if not value:
                return
            self.grid, self.smoothed_grid, self.plot, *_ = next(iter(value.values()))
            self.expression_gallery.set_figures([output[2].figure for output in value.values()])
            self.export_button.setEnabled(True)
            self.status.setText(f"完成：{len(value)} 个蛋白分别计算并显示；每张图保留自己的色阶及参数。")
            self.result_ready.emit({column: output[2] for column, output in value.items()})
            return
        grid, smoothed_grid, plot, valid, missing, is_constant = value
        self.grid = grid
        self.smoothed_grid = smoothed_grid
        self.plot = plot
        self._set_canvas_figure(plot.figure)
        self.export_button.setEnabled(plot is not None)
        warning = " Warning: expression values are constant; display range was padded." if is_constant else ""
        self.status.setText(f"Complete: {valid} valid cells; {missing} missing/invalid rows; display range {plot.color_range}.{warning}")
        self.result_ready.emit(plot)

    def _error(self, message: str, _traceback: str) -> None:
        self.status.setText(f"Expression analysis failed: {message}")

    def _finished(self) -> None:
        self.run_button.setEnabled(self.dataset is not None)
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(self.plot is not None)
        self.task = None

    def _set_canvas_figure(self, figure: Figure) -> None:
        """Attach a completed plot and draw it after Qt finalizes Canvas geometry."""
        self.canvas.figure = figure
        figure.set_canvas(self.canvas)
        self.open_figure_button.set_figure_available(True)
        self.canvas.updateGeometry()
        self._schedule_canvas_refresh(0)
        self._schedule_canvas_refresh(80)

    def _schedule_canvas_refresh(self, delay_ms: int = 100) -> None:
        """Queue a display-only redraw without recalculating expression data."""
        if not getattr(self, "_ui_disposed", False):
            self._canvas_refresh_timer.start(max(0, delay_ms))

    def _refresh_canvas_layout(self) -> None:
        """Synchronize the current Figure with the visible Canvas device pixels."""
        if not self.canvas.isVisible():
            return
        self.canvas.updateGeometry()
        width = self.canvas.width()
        height = self.canvas.height()
        if width < 2 or height < 2:
            return

        figure = self.canvas.figure
        pixel_ratio = float(self.canvas.device_pixel_ratio)
        target_width = width * pixel_ratio
        target_height = height * pixel_ratio
        current_width, current_height = figure.get_size_inches() * figure.dpi
        if abs(current_width - target_width) > 1 or abs(current_height - target_height) > 1:
            figure.set_size_inches(
                target_width / figure.dpi,
                target_height / figure.dpi,
                forward=False,
            )
        LOGGER.debug(
            "Protein heatmap canvas layout: window=%sx%s panel=%sx%s canvas=%sx%s "
            "figure=%.1fx%.1f dpi=%.1f ratio=%.2f",
            self.window().width(),
            self.window().height(),
            self.width(),
            self.height(),
            width,
            height,
            figure.get_figwidth(),
            figure.get_figheight(),
            figure.dpi,
            pixel_ratio,
        )
        self.canvas.draw_idle()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Debounce redraws while the protein heatmap page is resized."""
        super().resizeEvent(event)
        self._schedule_canvas_refresh(100)

    def showEvent(self, event: QShowEvent) -> None:
        """Refresh the plot after a hidden Protein heatmap tab becomes visible."""
        super().showEvent(event)
        self._schedule_canvas_refresh(0)
        self._schedule_canvas_refresh(80)
