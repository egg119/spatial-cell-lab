"""6.2 formal KDE page: two scientific inputs, existing Worker/Viewer/Export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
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

from spatial_protein_app.analysis.kernel_density import kernel_density_fingerprint, run_kernel_density
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.kernel_density_results import KernelDensityConfig, KernelDensityResult
from spatial_protein_app.services.export_artifact_providers import kernel_density_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.deferred_results import clear_result_display, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.figure_viewer import OpenFigureButton
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import populate_population_list, selected_populations
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.kernel_density_plots import build_kernel_density_figures


class _DensityScrollFigureButton(OpenFigureButton):
    """Reuse the independent Viewer, with bounded screen size for 6–12 type grids."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scroll_viewer = True

    def open_figure(self):
        viewer = super().open_figure()
        if viewer is not None:
            viewer.density_scroll = viewer.scroll
        return viewer


class CellDensityPanel(QWidget):
    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: KernelDensityResult | None = None
        self.task: CancellableTask | None = None
        self._generation = 0
        root = QVBoxLayout(self)
        self.parameters_box = QGroupBox("细胞密度热图 / Gaussian KDE (2D)")
        grid = ParameterGrid(self.parameters_box, native=card_native)
        self.populations = PopulationMultiSelect()
        self.grid_step = QDoubleSpinBox()
        self.grid_step.setDecimals(4)
        self.grid_step.setRange(.0001, 1e9)
        self.grid_step.setValue(15)
        self.grid_step.setSuffix(" µm")
        self.grid_step.setToolTip("只控制输出网格采样分辨率，不是核带宽；自动物理带宽随参数 JSON 保存。")
        grid.addWidget(QLabel("选择细胞类型，展示组织密度结果"), 0, 0)
        grid.addWidget(QLabel("用于密度估计的网格步长"), 0, 1)
        grid.addWidget(self.populations, 1, 0)
        grid.addWidget(self.grid_step, 1, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 1)
        grid.finish([("选择细胞类型", self.populations), ("密度网格步长", self.grid_step)], 2)
        root.addWidget(self.parameters_box)
        actions = QHBoxLayout()
        self.run_button, self.cancel_button, self.export_button = QPushButton("确认 / Run"), QPushButton("Cancel"), QPushButton("Export...")
        self.progress = QProgressBar()
        self.progress.setValue(0)
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("请选择细胞类型并确认运行。")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.results_tabs = ResultFlow()
        self.density_plot = ResponsiveFigureWidget(button_type=_DensityScrollFigureButton)
        self.density_plot.setMinimumHeight(400)
        self.plot_scroll = QScrollArea()
        self.plot_scroll.setWidgetResizable(True)
        self.plot_scroll.setWidget(self.density_plot)
        self.results_tabs.addTab(self.plot_scroll, "密度图")
        self.table_model = DataFrameTableModel()
        table = QTableView()
        table.setModel(self.table_model)
        self.results_tabs.addTab(table, "网格数据（预览 ≤5,000行）")
        root.addWidget(self.results_tabs, 1)
        self.export_coordinator = ExportCoordinator(task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(lambda busy: self.export_button.setEnabled(not busy and self.result is not None))
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.populations.itemChanged.connect(self.invalidate)
        self.grid_step.valueChanged.connect(self.invalidate)
        self._busy(False)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        reset_result_display(self)
        self.invalidate()
        self.dataset = dataset
        self.populations.blockSignals(True)
        self.populations.clear()
        column = dataset.field_mapping.get("classification_raw")
        if column is None or column not in dataset.frame:
            self.status.setText("请在 Import Data 映射分类字段；不从任意列猜测 CellType。")
        elif dataset.frame[column].nunique() > 256:
            self.status.setText("分类字段超过256类的选择器预算，请检查导入映射；未截断类别。")
        else:
            populate_population_list(self.populations, dataset, column, checked_values=set(dataset.frame[column].dropna().unique()))
            if self.populations.count() > 12:
                self.status.setText("已默认全选；每次最多运行12种类型，请取消部分选择后运行，不自动截断。")
            if len(dataset.sample_values()) != 1:
                self.status.setText("当前含多个 Sample：请分样本导入，或通过 Batch 按 Sample 运行；本页不合并/猜选样本。")
        self.populations.blockSignals(False)
        self._busy(False)

    def analysis_config(self, *, sample_id: str | None = None) -> KernelDensityConfig:
        if self.dataset is None:
            raise ValueError("请先导入数据。")
        field = self.dataset.field_mapping.get("classification_raw")
        if field is None or field not in self.dataset.frame:
            raise ValueError("请在 Import Data 映射 CellType 分类字段。")
        if sample_id is None:
            samples = self.dataset.sample_values()
            if len(samples) != 1:
                raise ValueError("当前含多个 Sample；请分样本导入或用 Batch，不合并/猜选样本。")
            sample_id = samples[0]
        types = tuple(str(p.value) for p in selected_populations(self.populations, field))
        return KernelDensityConfig(sample_id=sample_id, cell_type_column=field, selected_types=types, grid_step=self.grid_step.value())

    def invalidate(self, *_args: object) -> None:
        self._generation += 1
        if self.task is not None:
            self.task.cancel()
        self.task, self.result = None, None
        if clear_result_display(self):
            for viewer in self.density_plot.open_figure_button.open_viewers:
                viewer.close()
            self.density_plot.canvas.figure.clear()
            self.density_plot.canvas.draw_idle()
            self.density_plot.open_figure_button.set_figure_available(False)
        self.table_model.set_frame(pd.DataFrame())
        self.progress.setValue(0)
        self.status.setText("参数或数据已改变；请确认运行。旧结果和导出已失效。")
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
            fingerprint = kernel_density_fingerprint(self.dataset, config)
        except (ValueError, TypeError, RuntimeError) as error:
            self.invalidate()
            self.status.setText(str(error))
            return
        self.invalidate()
        generation, dataset = self._generation, self.dataset
        self._busy(True)
        self.status.setText("运行中：真实 Gaussian 点核强度与 ROI 边界校正；可取消。")
        def work(cancel, progress):
            return run_kernel_density(dataset, config, cancel_event=cancel, progress=progress)
        pool = getattr(self.task_runner, "pool", None)
        task = CancellableTask(work) if pool is not None else self.task_runner.submit(work)
        self.task = task

        def current():
            return generation == self._generation and self.task is task

        def complete(result):
            if not current() or task.cancel_event.is_set():
                return
            try:
                if kernel_density_fingerprint(dataset, config) != fingerprint:
                    raise ValueError("Dataset content changed; run again.")
                figures = build_kernel_density_figures(result)
            except (ValueError, TypeError, RuntimeError) as error:
                self.invalidate()
                self.status.setText(str(error))
                return
            self.result = result
            self.density_plot.setMinimumHeight(540 * len(result.types) + 50)
            self.density_plot.set_figure(figures["kde_density"])
            self.plot_scroll.verticalScrollBar().setValue(0)
            self.table_model.set_frame(result.table.head(5000))
            self.results_tabs.setCurrentIndex(0)
            self.progress.setValue(100)
            self.status.setText(f"完成：{len(result.types)} 类 KDE；Sample={result.parameters['sample_id']}，"
                f"h={result.parameters['bandwidth']:.3g} µm；各图独立数值色阶。 " + " ".join(result.warnings))
            self.result_ready.emit(result)

        def finish():
            if current():
                self.task = None
                self._busy(False)

        task.signals.result.connect(complete)
        task.signals.error.connect(lambda message, trace: self.status.setText("Analysis failed: " + message) if current() else None)
        task.signals.progress.connect(
            lambda value, message: (self.progress.setValue(value), self.status.setText(message)) if current() else None)
        task.signals.cancelled.connect(lambda: self.status.setText("Cancelled; no partial KDE result stored.") if current() else None)
        task.signals.finished.connect(finish)
        if pool is not None:
            pool.start(task)

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; stopping at the next bounded kernel/integration tile.")

    def export_results(self) -> None:
        if self.result is None or self.dataset is None:
            return
        try:
            if kernel_density_fingerprint(self.dataset, self.result.config) != self.result.parameters["input_fingerprint"]:
                raise ValueError("Dataset content changed; click Run before exporting.")
        except (ValueError, TypeError, RuntimeError) as error:
            self.invalidate()
            self.status.setText(str(error))
            return
        artifacts = kernel_density_export_artifacts(self.result, build_kernel_density_figures(self.result))
        self.export_coordinator.open(artifacts, default_prefix=timestamped_stem(self.result.parameters["sample_id"], "cell_density_kde"),
                                     default_folder=Path(self.dataset.source_path).parent / "exports")
