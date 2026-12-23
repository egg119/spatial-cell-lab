"""Method-specific content inside 6.3; shares formal Worker/Viewer/Export."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.local_association import local_input_fingerprint, run_local_association
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.local_association_results import LocalAssociationConfig, LocalAssociationResult
from spatial_protein_app.services.export_artifact_providers import local_association_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.deferred_results import clear_result_display, defer_parameter_redraw, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.population_multiselect import CellTypeSingleSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import coordinate_unit_label, populate_phenotype_sources
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.local_association_plots import build_local_association_figures


class LocalAssociationPanel(QWidget):
    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: LocalAssociationResult | None = None
        self.task: CancellableTask | None = None
        self._generation = 0
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.parameters_box = QGroupBox("局部空间关联 / Local pair mixing — 2D XY")
        grid = ParameterGrid(self.parameters_box, native=card_native)
        self.sample, self.phenotype_source = QComboBox(), QComboBox()
        self.type_a, self.type_b = CellTypeSingleSelect(), CellTypeSingleSelect()
        for combo in (self.type_a, self.type_b):
            combo.setEditable(True)
            combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            combo.setMinimumWidth(140)
            combo.view().setMinimumWidth(280)
            combo.setMaxVisibleItems(16)
            combo.completer().setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            combo.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.radius, self.sigma, self.kernel_radius, self.grid_step, self.point_size = [QDoubleSpinBox() for _ in range(5)]
        for spin, value in zip((self.radius, self.sigma, self.kernel_radius, self.grid_step, self.point_size),
                               (15, 15, 100, 5, 5), strict=True):
            spin.setDecimals(4)
            spin.setRange(.0001, 1e9)
            spin.setValue(value)
        self.point_size.setRange(.1, 1000)
        self.point_size.setSuffix(" pt²")
        self.radius.setToolTip("真实无序细胞对距离 ≤R，且整条边在同一 ROI 连通区域内；不是 Ripley 的严格 <r。")
        self.sigma.setToolTip("中点配对计数的 Gaussian 标准差 S；先平滑 O/T，再计算 log 比。")
        self.kernel_radius.setToolTip("Gaussian 截断半径 H；欧氏核可跨同一区域孔洞两岸，不能跨分离岛。")
        self.grid_step.setToolTip("中点沉积与输出格点的实际步长 δ，不是屏幕像素。超限必须手动调整，不会自动粗化。")
        controls = (("细胞类型 A", self.type_a), ("细胞类型 B", self.type_b), ("空间半径 R", self.radius),
                    ("数据平滑程度 S", self.sigma), ("平滑核半径 H", self.kernel_radius), ("相关性精细度（步长）", self.grid_step),
                    ("细胞点尺寸（仅显示）", self.point_size), ("Sample", self.sample), ("CellType 字段", self.phenotype_source))
        for index, (label, widget) in enumerate(controls):
            row, col = divmod(index, 3)
            grid.addWidget(QLabel(label), row, col * 2)
            grid.addWidget(widget, row, col * 2 + 1)
        grid.finish(controls)
        root.addWidget(self.parameters_box)
        actions = QHBoxLayout()
        self.run_button, self.cancel_button, self.export_button = QPushButton("Run"), QPushButton("Cancel"), QPushButton("Export...")
        self.progress = QProgressBar()
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("Import data; choose different A/B types. "
                             "Default scales are editable examples, not universal recommendations.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.tabs = ResultFlow()
        self.plots = {key: ResponsiveFigureWidget() for key in ("local_association_map", "local_association_support")}
        for key, title in (("local_association_map", "局部关联图"), ("local_association_support", "有效支持图")):
            self.tabs.addTab(self.plots[key], title)
        self.enhance_contrast = QPushButton("增强红蓝对比")
        self.enhance_contrast.setObjectName("enhanceLocalAssociationContrast")
        self.enhance_contrast.setCheckable(True)
        self.enhance_contrast.setToolTip("仅增强红蓝颜色对比；不重新计算，不改变分数、有效支持区或统计门槛。再次点击恢复普通显示。")
        self.plots["local_association_map"].toolbar_row.layout().insertWidget(2, self.enhance_contrast)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        self.table_selector = QComboBox()
        self.table_selector.addItems(["Grid scores / O / E / support / reasons", "Components / nA / nB / null probability",
                                      "Cell identities", "Visible pairs"])
        self.table_model = DataFrameTableModel()
        table = QTableView()
        table.setModel(self.table_model)
        table_layout.addWidget(self.table_selector)
        table_layout.addWidget(QLabel("Preview ≤5,000 rows. CSV exports contain all rows, including undefined/outside grid centers."))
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
        self.type_a.currentTextChanged.connect(self.invalidate)
        self.type_b.currentTextChanged.connect(self.invalidate)
        for spin in (self.radius, self.sigma, self.kernel_radius, self.grid_step):
            spin.valueChanged.connect(self.invalidate)
        self.point_size.valueChanged.connect(self._redraw)
        self.enhance_contrast.toggled.connect(self._redraw)
        self.table_selector.currentIndexChanged.connect(self._table)
        self._busy(False)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        reset_result_display(self)
        self.invalidate()
        self.dataset = dataset
        self.sample.blockSignals(True)
        self.sample.clear()
        if len(dataset.sample_values()) != 1:
            self.sample.addItem("请选择 Sample / Select Sample", None)
        for value in dataset.sample_values():
            self.sample.addItem(value, value)
        self.sample.blockSignals(False)
        populate_phenotype_sources(self.phenotype_source, dataset)
        unit = " " + coordinate_unit_label(dataset.coordinate_unit)
        for spin in (self.radius, self.sigma, self.kernel_radius, self.grid_step):
            spin.setSuffix(unit)
        self._refresh_types()

    def _refresh_types(self) -> None:
        self.invalidate()
        values = []
        if self.dataset is not None and self.sample.currentData() is not None and self.phenotype_source.currentData() is not None:
            frame = self.dataset.frame
            mapping = self.dataset.field_mapping.get("sample_id")
            if mapping:
                frame = frame.loc[frame[mapping].astype(str).eq(self.sample.currentData())]
            values = sorted(frame[str(self.phenotype_source.currentData())].dropna().astype(str).unique())
        for combo in (self.type_a, self.type_b):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(values)
            combo.blockSignals(False)
        if len(values) > 1:
            self.type_b.setCurrentIndex(1)
        self._busy(False)

    def analysis_config(self, *, sample_id: str | None = None) -> LocalAssociationConfig:
        sample = sample_id if sample_id is not None else self.sample.currentData()
        field = self.phenotype_source.currentData()
        a, b = self.type_a.currentText(), self.type_b.currentText()
        if sample is None or field is None:
            raise ValueError("请选择一个 Sample 和 CellType 字段；不合并样本。")
        if a == b or self.type_a.findText(a) < 0 or self.type_b.findText(b) < 0:
            raise ValueError("请选择两个不同的真实 CellType / Choose different A/B types from the list.")
        return LocalAssociationConfig(sample_id=str(sample), cell_type_column=str(field), type_a=a, type_b=b,
            radius=self.radius.value(), sigma=self.sigma.value(), kernel_radius=self.kernel_radius.value(),
            grid_step=self.grid_step.value(), point_size=self.point_size.value(), enhance_contrast=self.enhance_contrast.isChecked())

    def invalidate(self, *_args: object) -> None:
        self._generation += 1
        if self.task is not None:
            self.task.cancel()
        self.task, self.result = None, None
        if clear_result_display(self):
            for widget in self.plots.values():
                for viewer in widget.open_figure_button.open_viewers:
                    viewer.close()
                widget.canvas.figure.clear()
                widget.canvas.draw_idle()
                widget.open_figure_button.set_figure_available(False)
        self.table_model.set_frame(pd.DataFrame())
        self.status.setText("参数或方法已改变；请确认运行。当前结果和导出已失效。")
        self.progress.setValue(0)
        self._busy(False)
        self.result_invalidated.emit()

    def _busy(self, busy: bool) -> None:
        self.parameters_box.setEnabled(not busy)
        self.run_button.setEnabled(not busy and self.dataset is not None)
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self.result is not None)
        display = getattr(self, "deferred_display", None)
        self.enhance_contrast.setEnabled(not busy and (self.result is not None or bool(display and display.has_display)))

    def run(self) -> None:
        if self.dataset is None or self.task is not None:
            return
        try:
            config = self.analysis_config()
            fingerprint = local_input_fingerprint(self.dataset, config)
        except (ValueError, TypeError) as error:
            self.invalidate()
            self.status.setText(str(error))
            return
        self.invalidate()
        generation, dataset = self._generation, self.dataset

        def work(cancel, progress):
            result = run_local_association(dataset, config, cancel_event=cancel, progress=progress)
            return result, build_local_association_figures(result)

        self._busy(True)
        self.status.setText("运行中：真实半径配对、分量内解析期望与局部混合；可取消。")
        pool = getattr(self.task_runner, "pool", None)
        task = CancellableTask(work) if pool is not None else self.task_runner.submit(work)
        self.task = task

        def current():
            return generation == self._generation and self.task is task

        def complete(payload):
            if not current() or task.cancel_event.is_set():
                return
            try:
                if local_input_fingerprint(dataset, config) != fingerprint:
                    raise ValueError("Dataset content changed; run again.")
            except (ValueError, TypeError) as error:
                self.invalidate()
                self.status.setText(str(error))
                return
            self.result, figures = payload
            for key, figure in figures.items():
                self.plots[key].set_figure(figure)
            self._table()
            p = self.result.parameters
            self.tabs.setCurrentIndex(0)
            self.progress.setValue(100)
            self.status.setText(f"完成：{p['n_selected_in_W']:,} cells; {p['n_pairs']:,} pairs; "
                f"defined {p['n_defined_centers']:,}/{p['n_in_window_centers']:,} centers. N/A is not zero.")
            self.result_ready.emit(self.result)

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
            self.status.setText("Cancellation requested; current bounded operation finishes safely, no partial result accepted.")

    def _table(self) -> None:
        if self.result is not None:
            self.table_model.set_frame((self.result.grid, self.result.components, self.result.cells, self.result.pairs)[
                self.table_selector.currentIndex()].head(5000))

    def _redraw(self) -> None:
        if defer_parameter_redraw(self):
            return
        if self.result is not None:
            display = {"point_size": self.point_size.value(), "enhance_contrast": self.enhance_contrast.isChecked()}
            parameters = self.result.parameters | display | {"display": self.result.parameters["display"] | display}
            self.result = replace(self.result, config=replace(self.result.config, **display), parameters=parameters)
            for key, figure in build_local_association_figures(self.result).items():
                self.plots[key].set_figure(figure)
            self.result_ready.emit(self.result)

    def export_results(self) -> None:
        if self.result is None or self.dataset is None:
            return
        try:
            if local_input_fingerprint(self.dataset, self.result.config) != self.result.parameters["input_fingerprint"]:
                raise ValueError("Dataset content changed; click Run before exporting.")
        except (ValueError, TypeError) as error:
            self.invalidate()
            self.status.setText(str(error))
            return
        artifacts = local_association_export_artifacts(self.result, build_local_association_figures(self.result))
        self.export_coordinator.open(artifacts, default_prefix=timestamped_stem(self.result.parameters["sample_id"], "local_association"),
                                     default_folder=Path(self.dataset.source_path).parent / "exports")
