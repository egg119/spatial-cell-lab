"""Incremental method-specific CPCF page, sharing formal services with 6.3."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
from PySide6.QtCore import QEvent, Qt, Signal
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

from spatial_protein_app.analysis.cpcf import cpcf_annuli, cpcf_input_fingerprint, run_cpcf
from spatial_protein_app.models.cpcf_results import CPCFConfig, CPCFResult
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.services.export_artifact_providers import cpcf_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.deferred_results import clear_result_display, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.figure_viewer import OpenFigureButton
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
from spatial_protein_app.visualization.cpcf_plots import build_cpcf_figures, cpcf_figure


class _CPCFScrollFigureButton(OpenFigureButton):
    """Keep the existing independent Viewer, adding local scrolling for tall grids."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scroll_viewer = True

    def open_figure(self):
        viewer = super().open_figure()
        if viewer is not None:
            viewer.cpcf_scroll = viewer.scroll
        return viewer


class CPCFPanel(QWidget):
    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: CPCFResult | None = None
        self.task: CancellableTask | None = None
        self._generation = 0
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.parameters_box = QGroupBox("细胞类型之间的交叉对相关函数计算 / CPCF (2D)")
        grid = ParameterGrid(self.parameters_box, native=card_native)
        self.sample, self.phenotype_source = QComboBox(), QComboBox()
        grid.addWidget(QLabel("Sample"), 0, 0)
        grid.addWidget(self.sample, 0, 1)
        grid.addWidget(QLabel("CellType 字段"), 0, 2)
        grid.addWidget(self.phenotype_source, 0, 3, 1, 3)
        self.populations = PopulationMultiSelect()
        grid.addWidget(QLabel("选择细胞类型，完整成对分析（含 Self）"), 1, 0, 1, 6)
        grid.addWidget(self.populations, 2, 0, 1, 6)
        self.maximum_distance, self.search_step, self.width = [QDoubleSpinBox() for _ in range(3)]
        for col, (label, spin, default) in enumerate((("设置最大距离", self.maximum_distance, 100),
                ("设置计算步长", self.search_step, 10), ("设置计算宽度", self.width, 10))):
            spin.setDecimals(4)
            spin.setRange(.0001, 1e9)
            spin.setValue(default)
            grid.addWidget(QLabel(label), 3, 2 * col)
            grid.addWidget(spin, 3, 2 * col + 1)
            spin.valueChanged.connect(self.invalidate)
        self.maximum_distance.setToolTip("最大半径中心，不是硬距离上界。100/10/10 最后一环为 [95,105)。")
        self.search_step.setToolTip("正半径中心从步长开始；非整倍数时补最大中心。不添加人为 g(0)=0。")
        self.width.setToolTip("中心式环带 [max(0,r−宽度/2), r+宽度/2)，包含内界、不包含外界；可与相邻环带重叠。")
        grid.finish([("样本", self.sample), ("CellType 字段", self.phenotype_source),
            ("选择细胞类型，完整成对分析（含 Self）", self.populations), ("设置最大距离", self.maximum_distance),
            ("设置计算步长", self.search_step), ("设置计算宽度", self.width)])
        root.addWidget(self.parameters_box)
        actions = QHBoxLayout()
        self.run_button, self.cancel_button, self.export_button = QPushButton("确认 / Run"), QPushButton("Cancel"), QPushButton("Export...")
        self.progress = QProgressBar()
        self.progress.setValue(0)
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("请选择至少两种细胞类型；运行全部 Self / 有向 Cross 配对。")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.tabs = ResultFlow()
        plot_page = QWidget()
        layout = QVBoxLayout(plot_page)
        self.plot = ResponsiveFigureWidget(button_type=_CPCFScrollFigureButton)
        self.plot.open_figure_button.explicit_title = "CPCF — all source/target pairs"
        self.plot.setMinimumHeight(560)
        self.plot_scroll = QScrollArea()
        self.plot_scroll.setWidgetResizable(True)
        self.plot_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.plot_scroll.setWidget(self.plot)
        self.plot_scroll.viewport().installEventFilter(self)
        layout.addWidget(self.plot_scroll, 1)
        self.tabs.addTab(plot_page, "CPCF 曲线")
        self.table_model = DataFrameTableModel()
        table = QTableView()
        table.setModel(self.table_model)
        self.tabs.addTab(table, "结果表（预览 ≤5,000行）")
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
        self._busy(False)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        reset_result_display(self)
        self.invalidate()
        self.dataset = dataset
        self.sample.blockSignals(True)
        self.sample.clear()
        if len(dataset.sample_values()) != 1:
            self.sample.addItem("请选择 Sample / Select Sample", None)
        for sample in dataset.sample_values():
            self.sample.addItem(sample, sample)
        self.sample.blockSignals(False)
        populate_phenotype_sources(self.phenotype_source, dataset)
        for spin in (self.maximum_distance, self.search_step, self.width):
            spin.setSuffix(" " + coordinate_unit_label(dataset.coordinate_unit))
        self._refresh_types()

    def _refresh_types(self) -> None:
        self.invalidate()
        self.populations.blockSignals(True)
        self.populations.clear()
        if self.dataset is not None and self.sample.currentData() is not None and self.phenotype_source.currentData() is not None:
            frame = self.dataset.frame
            mapping = self.dataset.field_mapping.get("sample_id")
            if mapping:
                frame = frame.loc[frame[mapping].astype(str).eq(self.sample.currentData())]
            # No default hidden subset: choose explicitly, without selecting >64 panels by accident.
            column = str(self.phenotype_source.currentData())
            if frame[column].nunique() > 256:
                self.status.setText("当前字段超过256类的选择器预算，请选择真正的 CellType 字段；未截断类别。")
            else:
                populate_population_list(self.populations, replace(self.dataset, frame=frame), column, checked_values=set())
        self.populations.blockSignals(False)
        self._busy(False)

    def analysis_config(self, *, sample_id: str | None = None) -> CPCFConfig:
        sample = sample_id if sample_id is not None else self.sample.currentData()
        field = self.phenotype_source.currentData()
        if sample is None or field is None:
            raise ValueError("请选择一个 Sample 和 CellType 字段；不合并样本。")
        types = tuple(str(p.value) for p in selected_populations(self.populations, str(field)))
        config = CPCFConfig(sample_id=str(sample), cell_type_column=str(field), selected_types=types,
            maximum_distance=self.maximum_distance.value(), search_step=self.search_step.value(), width=self.width.value())
        cpcf_annuli(config)
        return config

    def invalidate(self, *_args: object) -> None:
        self._generation += 1
        if self.task is not None:
            self.task.cancel()
        self.task, self.result = None, None
        if clear_result_display(self):
            for viewer in self.plot.open_figure_button.open_viewers:
                viewer.close()
            self.plot.canvas.figure.clear()
            self.plot.canvas.draw_idle()
            self.plot.open_figure_button.set_figure_available(False)
            self.plot.setMinimumHeight(560)
        self.table_model.set_frame(pd.DataFrame())
        self.progress.setValue(0)
        self.status.setText("参数、数据或方法已改变；请确认运行。旧结果和导出已失效。")
        self._busy(False)
        self.result_invalidated.emit()

    def _busy(self, busy: bool) -> None:
        self.parameters_box.setEnabled(not busy)
        self.run_button.setEnabled(not busy and self.dataset is not None)
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self.result is not None)

    def run(self) -> None:
        if self.dataset is None or self.task is not None:
            return
        try:
            config = self.analysis_config()
            fingerprint = cpcf_input_fingerprint(self.dataset, config)
        except (ValueError, TypeError) as error:
            self.invalidate()
            self.status.setText(str(error))
            return
        self.invalidate()
        generation, dataset = self._generation, self.dataset

        def work(cancel, progress):
            return run_cpcf(dataset, config, cancel_event=cancel, progress=progress)

        self._busy(True)
        self.status.setText("运行中：逐中心可见环带校正与全部成对计算；可取消。")
        pool = getattr(self.task_runner, "pool", None)
        task = CancellableTask(work) if pool is not None else self.task_runner.submit(work)
        self.task = task

        def current():
            return generation == self._generation and self.task is task

        def complete(result):
            if not current() or task.cancel_event.is_set():
                return
            try:
                if cpcf_input_fingerprint(dataset, config) != fingerprint:
                    raise ValueError("Dataset content changed; run again.")
            except (ValueError, TypeError) as error:
                self.invalidate()
                self.status.setText(str(error))
                return
            self.result = result
            self._resize_grid()
            self.plot.set_figure(cpcf_figure(result, for_export=False))
            self.plot_scroll.verticalScrollBar().setValue(0)
            self.table_model.set_frame(result.curves.head(5000))
            self.tabs.setCurrentIndex(0)
            self.progress.setValue(100)
            self.status.setText(f"完成：{len(result.pairs)} 配对，{len(result.curves)} 行；"
                f"W={result.parameters['window_source']}. " + " ".join(result.warnings))
            self.result_ready.emit(result)

        def finish():
            if current():
                self.task = None
                self._busy(False)

        task.signals.result.connect(complete)
        task.signals.error.connect(lambda message, trace: self.status.setText("Analysis failed: " + message) if current() else None)
        task.signals.progress.connect(
            lambda value, message: (self.progress.setValue(value), self.status.setText(message)) if current() else None)
        task.signals.cancelled.connect(lambda: self.status.setText("Cancelled; no partial result stored.") if current() else None)
        task.signals.finished.connect(finish)
        if pool is not None:
            pool.start(task)

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; bounded geometry/query operation finishes safely; no partial result.")

    def _resize_grid(self) -> None:
        if self.result is not None:
            n = len(self.result.config.selected_types)
            self.plot.setMinimumHeight(max(560, self.plot_scroll.viewport().width() + 70 * n))

    def eventFilter(self, watched, event):
        if watched is self.plot_scroll.viewport() and event.type() == QEvent.Type.Resize:
            self._resize_grid()
        return super().eventFilter(watched, event)

    def export_results(self) -> None:
        if self.result is None or self.dataset is None:
            return
        try:
            if cpcf_input_fingerprint(self.dataset, self.result.config) != self.result.parameters["input_fingerprint"]:
                raise ValueError("Dataset content changed; click Run before exporting.")
        except (ValueError, TypeError) as error:
            self.invalidate()
            self.status.setText(str(error))
            return
        artifacts = cpcf_export_artifacts(self.result, build_cpcf_figures(self.result))
        self.export_coordinator.open(artifacts, default_prefix=timestamped_stem(self.result.parameters["sample_id"], "cpcf"),
                                     default_folder=Path(self.dataset.source_path).parent / "exports")
