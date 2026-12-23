"""M5A sub-analysis inside the existing 5.3 page; reuses all formal UI services."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.grid_cooccurrence import grid_input_fingerprint, run_grid_cooccurrence
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.grid_cooccurrence_results import GridCooccurrenceConfig, GridCooccurrenceResult
from spatial_protein_app.services.export_artifact_providers import grid_cooccurrence_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import TaskRunner
from spatial_protein_app.ui.deferred_results import clear_result_display, defer_parameter_redraw, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import (
    coordinate_unit_label,
    populate_phenotype_sources,
    populate_population_list,
    selected_populations,
)
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.grid_cooccurrence_plots import build_grid_cooccurrence_figures


class GridCooccurrencePanel(QWidget):
    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: GridCooccurrenceResult | None = None
        self.task = None
        self._generation = 0
        self._population_error = ""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.parameters_box = QGroupBox("网格共现分析 / Grid cooccurrence")
        grid = ParameterGrid(self.parameters_box, native=card_native)
        self.sample, self.phenotype_source = QComboBox(), QComboBox()
        grid.addWidget(QLabel("Sample"), 0, 0)
        grid.addWidget(self.sample, 0, 1)
        grid.addWidget(QLabel("CellType 字段"), 0, 2)
        grid.addWidget(self.phenotype_source, 0, 3)
        self.populations = PopulationMultiSelect()
        grid.addWidget(QLabel("细胞类型（默认全选）"), 1, 0)
        grid.addWidget(self.populations, 1, 1, 1, 5)
        self.grid_shape = QComboBox()
        self.grid_shape.addItem("正方形 / Square", "square")
        self.grid_shape.addItem("六边形 / Hexagon", "hex")
        self.side_length = QDoubleSpinBox()
        self.side_length.setDecimals(4)
        self.side_length.setRange(.0001, 1e9)
        self.side_length.setValue(226)
        self.side_length.setToolTip("正方形的边长；规则六边形的边长=中心至顶点距离。226仅为可编辑示例，请按实际组织尺度选择。")
        self.point_size = QDoubleSpinBox()
        self.point_size.setRange(.1, 1000)
        self.point_size.setValue(5)
        self.point_size.setSuffix(" pt²")
        for col, (label, control) in enumerate((("网格类型", self.grid_shape), ("网格边长", self.side_length),
                                               ("细胞点尺寸（仅显示）", self.point_size))):
            grid.addWidget(QLabel(label), 2, col * 2)
            grid.addWidget(control, 2, col * 2 + 1)
        grid.finish([("样本", self.sample), ("CellType 字段", self.phenotype_source),
            ("细胞类型", self.populations), ("样方形状", self.grid_shape), ("样方边长", self.side_length),
            ("细胞点尺寸（仅显示）", self.point_size)])
        root.addWidget(self.parameters_box)
        actions = QHBoxLayout()
        self.run_button, self.cancel_button, self.export_button = QPushButton("Run"), QPushButton("Cancel"), QPushButton("Export...")
        self.progress = QProgressBar()
        self.progress.setValue(0)
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("Import data, choose a Sample and click Run.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.tabs = ResultFlow()
        self.plots = {key: ResponsiveFigureWidget() for key in ("grid_cooccurrence_map", "grid_cooccurrence_matrix")}
        self.tabs.addTab(self.plots["grid_cooccurrence_map"], "网格空间图")
        self.matrix_scroll = QScrollArea()
        self.matrix_scroll.setWidgetResizable(True)
        self.matrix_scroll.setWidget(self.plots["grid_cooccurrence_matrix"])
        self.tabs.addTab(self.matrix_scroll, "共现 Z 矩阵")
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        self.table_selector = QComboBox()
        self.table_selector.addItems(["CellType pair statistics", "Grid counts / actual clipped area", "Cell → grid assignments"])
        self.table_model = DataFrameTableModel()
        table = QTableView()
        table.setModel(self.table_model)
        table_layout.addWidget(self.table_selector)
        table_layout.addWidget(QLabel("Preview ≤5,000 rows. Export includes all rows; grid centers refer to unclipped lattice cells."))
        table_layout.addWidget(table)
        self.tabs.addTab(table_page, "结果表")
        root.addWidget(self.tabs, 1)
        self.export_coordinator = ExportCoordinator(task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(lambda busy: self.export_button.setEnabled(not busy and self.result is not None))
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.sample.currentIndexChanged.connect(self._refresh_types)
        self.phenotype_source.currentIndexChanged.connect(self._refresh_types)
        self.populations.itemChanged.connect(self.invalidate)
        self.grid_shape.currentIndexChanged.connect(self.invalidate)
        self.side_length.valueChanged.connect(self.invalidate)
        self.point_size.valueChanged.connect(self._redraw)
        self.table_selector.currentIndexChanged.connect(self._table)
        self._busy(False)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        reset_result_display(self)
        self.invalidate()
        self.dataset = dataset
        self.sample.blockSignals(True)
        self.sample.clear()
        values = dataset.sample_values()
        if len(values) != 1:
            self.sample.addItem("请选择 Sample / Select Sample", None)
        for sample in values:
            self.sample.addItem(sample, sample)
        self.sample.blockSignals(False)
        populate_phenotype_sources(self.phenotype_source, dataset)
        self.side_length.setSuffix(" " + coordinate_unit_label(dataset.coordinate_unit))
        self._refresh_types()
        self._busy(False)

    def _refresh_types(self) -> None:
        self._population_error = ""
        self.invalidate()
        self.populations.blockSignals(True)
        self.populations.clear()
        if self.dataset is not None and self.sample.currentData() is not None and self.phenotype_source.currentData() is not None:
            column = str(self.phenotype_source.currentData())
            frame = self.dataset.frame
            mapping = self.dataset.field_mapping.get("sample_id")
            if mapping:
                frame = frame.loc[frame[mapping].astype(str).eq(self.sample.currentData())]
            values = frame[column].dropna().unique()
            if len(values) > GridCooccurrenceConfig().max_types:
                self.populations.blockSignals(False)
                self._population_error = (f"当前字段有 {len(values):,} 类，超过本界面的 64 类预算。"
                                          "请换 CellType 字段或预先筛选数据；不会自动截断类别。")
                self.status.setText(self._population_error)
                self._busy(False)
                return
            subset = replace(self.dataset, frame=frame)
            populate_population_list(self.populations, subset, column, checked_values=set(values))
        self.populations.blockSignals(False)
        self._busy(False)

    def analysis_config(self, *, sample_id: str | None = None) -> GridCooccurrenceConfig:
        sample = sample_id if sample_id is not None else self.sample.currentData()
        column = self.phenotype_source.currentData()
        if sample is None or column is None:
            raise ValueError("请选择一个 Sample 和 CellType 字段；禁止合并多个样本。")
        types = tuple(str(p.value) for p in selected_populations(self.populations, str(column)))
        if not types:
            raise ValueError("请选择至少一种细胞类型。")
        return GridCooccurrenceConfig(sample_id=str(sample), cell_type_column=str(column), selected_types=types,
            grid_shape=str(self.grid_shape.currentData()), side_length=self.side_length.value(), point_size=self.point_size.value())

    def invalidate(self, *_args: object) -> None:
        self._generation += 1
        if self.task is not None:
            self.task.cancel()
        self.task = None
        self.result = None
        if hasattr(self, "plots"):
            if clear_result_display(self):
                for widget in self.plots.values():
                    for viewer in widget.open_figure_button.open_viewers:
                        viewer.close()
                    widget.canvas.figure.clear()
                    widget.canvas.draw_idle()
                    widget.open_figure_button.set_figure_available(False)
            self.table_model.set_frame(pd.DataFrame())
            self.progress.setValue(0)
            self._busy(False)
            self.status.setText(self._population_error or "参数已改变；请确认生成新结果。当前结果和导出已失效。")
        self.result_invalidated.emit()

    def _busy(self, busy: bool) -> None:
        self.parameters_box.setEnabled(not busy)
        self.run_button.setEnabled(not busy and self.dataset is not None and self.populations.count() > 0)
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self.result is not None)

    def run(self) -> None:
        if self.dataset is None:
            return
        try:
            config = self.analysis_config()
            fingerprint = grid_input_fingerprint(self.dataset, config)
        except (ValueError, TypeError) as error:
            self.invalidate()
            self.status.setText(str(error))
            return
        self.invalidate()
        generation, dataset = self._generation, self.dataset

        def work(cancel, progress):
            result = run_grid_cooccurrence(dataset, config, cancel_event=cancel, progress=progress)
            if cancel.is_set():
                return None
            return result, build_grid_cooccurrence_figures(result)

        self._busy(True)
        self.progress.setValue(0)
        self.status.setText("运行中：构建网格、统计共现及解析零模型；可取消。")
        task = self.task_runner.submit(work)
        self.task = task

        def current():
            return generation == self._generation and self.task is task

        def complete(payload):
            if not current() or task.cancel_event.is_set():
                return
            try:
                if grid_input_fingerprint(dataset, config) != fingerprint:
                    raise ValueError("Dataset content changed during computation; run again.")
            except (ValueError, TypeError) as error:
                self.invalidate()
                self.status.setText(str(error))
                return
            self.result, figures = payload
            for key, figure in figures.items():
                self.plots[key].set_figure(figure)
            self._matrix_size()
            self._table()
            self.tabs.setCurrentIndex(0)
            self.status.setText(f"完成：{len(self.result.cells):,} cells / {len(self.result.grids):,} grids; "
                f"window={self.result.parameters['window_source']}. " + " ".join(self.result.warnings))
            self.progress.setValue(100)
            self.result_ready.emit(self.result)

        def finish():
            if current():
                if task.cancel_event.is_set() and self.result is None:
                    self.status.setText("Cancelled; no partial result stored.")
                self.task = None
                self._busy(False)

        task.signals.result.connect(complete)
        task.signals.error.connect(lambda message, trace: self.status.setText("Analysis failed: " + message) if current() else None)
        task.signals.progress.connect(
            lambda value, message: (self.progress.setValue(value), self.status.setText(message)) if current() else None)
        task.signals.cancelled.connect(lambda: self.status.setText("Cancelled; no partial result stored.") if current() else None)
        task.signals.finished.connect(finish)

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; no partial result will be accepted.")

    def _matrix_size(self) -> None:
        if self.result is not None:
            self.plots["grid_cooccurrence_matrix"].setMinimumSize(max(600, len(self.result.types) * 27 + 200),
                                                                 max(380, len(self.result.types) * 25 + 170))

    def _table(self) -> None:
        if self.result is not None:
            table = (self.result.pairs, self.result.grids, self.result.cells)[self.table_selector.currentIndex()]
            self.table_model.set_frame(table.head(5000))

    def _redraw(self) -> None:
        if defer_parameter_redraw(self):
            return
        if self.result is None:
            return
        self.result.parameters["display"]["point_size"] = self.point_size.value()
        self.result = replace(self.result, config=replace(self.result.config, point_size=self.point_size.value()))
        for key, figure in build_grid_cooccurrence_figures(self.result).items():
            self.plots[key].set_figure(figure)
        self.result_ready.emit(self.result)

    def export_results(self) -> None:
        if self.result is None or self.dataset is None:
            return
        try:
            if grid_input_fingerprint(self.dataset, self.result.config) != self.result.parameters["input_fingerprint"]:
                raise ValueError("Dataset content changed; click Run before exporting.")
        except (ValueError, TypeError) as error:
            self.invalidate()
            self.status.setText(str(error))
            return
        artifacts = grid_cooccurrence_export_artifacts(self.result, build_grid_cooccurrence_figures(self.result))
        self.export_coordinator.open(artifacts, default_prefix=timestamped_stem(self.result.parameters["sample_id"], "grid_cooccurrence"),
                                     default_folder=Path(self.dataset.source_path).parent / "exports")
