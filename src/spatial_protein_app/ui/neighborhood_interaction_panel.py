"""M4R: the sole neighborhood computation owner, mounted at existing 5.2."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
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
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.neighborhood_interaction import run_neighborhood_interaction
from spatial_protein_app.analysis.populations import population_values
from spatial_protein_app.models.cell_graph_results import CellGraphConfig
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.neighborhood_interaction_results import NeighborhoodInteractionConfig, NeighborhoodInteractionResult
from spatial_protein_app.services.export_artifact_providers import neighborhood_interaction_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.deferred_results import clear_result_display, defer_parameter_redraw, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import (
    make_combo_layout_compact,
    populate_phenotype_sources,
    populate_population_list,
    selected_populations,
)
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.neighborhood_interaction_plots import CLUSTER_FIGURES, build_neighborhood_interaction_figures


def input_token(dataset: SpatialDataset) -> str:
    """Local invalidation guard, not a graph cache or a replacement M2 fingerprint."""
    payload = pd.util.hash_pandas_object(dataset.frame, index=True).to_numpy().tobytes()
    context = (dataset.field_mapping, dataset.coordinate_unit, str(dataset.source_path),
               dataset.metadata.get("invert_y", False), [(key, region.geometry.wkb_hex) for key, region in sorted(dataset.regions.items())])
    return sha256(payload + repr(context).encode("utf-8")).hexdigest()


class NeighborhoodInteractionPanel(QWidget):
    result_ready = Signal(object)
    result_invalidated = Signal()
    display_changed = Signal(object)

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: NeighborhoodInteractionResult | None = None
        self.task: CancellableTask | None = None
        self._generation = 0
        self._result_token: str | None = None
        self._result_config: NeighborhoodInteractionConfig | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.main_parameters = QGroupBox("空间聚类分析 — 邻域组成聚类")
        main = ParameterGrid(self.main_parameters, native=card_native)
        self.hop_range, self.cluster_count = QSpinBox(), QSpinBox()
        self.hop_range.setRange(1, 3)
        self.hop_range.setValue(3)
        self.cluster_count.setRange(1, 32)
        self.cluster_count.setValue(5)
        self.point_size = QDoubleSpinBox()
        self.point_size.setRange(.1, 1000)
        self.point_size.setValue(5)
        self.point_size.setSuffix(" pt²")
        self.point_size.setToolTip("仅控制 Matplotlib 点面积，不是细胞真实直径，不影响分析。")
        for i, (label, widget) in enumerate((("邻域邻接范围（图 hop）", self.hop_range),
                ("聚类数量", self.cluster_count), ("细胞点尺寸", self.point_size))):
            main.addWidget(QLabel(label), 0, i)
            main.addWidget(widget, 1, i)
        self.sample, self.phenotype_source = QComboBox(), QComboBox()
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        self.seed.setValue(42)
        self.populations = PopulationMultiSelect()
        for i, (label, widget) in enumerate((("Sample", self.sample), ("CellType 字段", self.phenotype_source),
                                            ("随机种子", self.seed))):
            main.addWidget(QLabel(label), 2, i)
            main.addWidget(widget, 3, i)
            if isinstance(widget, QComboBox):
                make_combo_layout_compact(widget)
        main.addWidget(QLabel("参与建图的细胞类型（默认全选）"), 4, 0, 1, 3)
        main.addWidget(self.populations, 5, 0, 1, 3)
        main.finish([("邻域邻接范围（图 hop）", self.hop_range), ("聚类数量", self.cluster_count),
            ("细胞点尺寸", self.point_size), ("样本", self.sample), ("CellType 字段", self.phenotype_source),
            ("随机种子", self.seed), ("参与建图的细胞类型", self.populations)])
        root.addWidget(self.main_parameters)
        actions = QHBoxLayout()
        self.run_button, self.cancel_button, self.export_button = (QPushButton(t) for t in ("Run Analysis", "Cancel", "Export..."))
        self.progress = QProgressBar()
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("导入数据后运行；固定 Delaunay 2D / No ROI。每次拟合所选 Sample。")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.export_coordinator = ExportCoordinator(self.task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(lambda busy: self.export_button.setEnabled(not busy and self.result is not None))
        self.results_tabs = ResultFlow()
        self.plots: dict[str, ResponsiveFigureWidget] = {}
        for key, name in (("neighborhood_spatial", "邻域空间图"), ("neighborhood_voronoi", "Voronoi"),
                ("neighborhood_composition", "组成热图")):
            widget = ResponsiveFigureWidget()
            self.plots[key] = widget
            self.results_tabs.addTab(widget, name)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        self.table_selector = QComboBox()
        self.table_selector.addItems(["逐细胞分类", "累计邻域特征", "类群摘要"])
        self.table_model = DataFrameTableModel()
        table = QTableView()
        table.setModel(self.table_model)
        table_layout.addWidget(self.table_selector)
        table_layout.addWidget(QLabel("预览前 5,000 行；完整数据通过 Export 导出。"))
        table_layout.addWidget(table, 1)
        self.results_tabs.addTab(table_page, "结果表")
        root.addWidget(self.results_tabs, 1)
        self.table_selector.currentIndexChanged.connect(self._refresh_table)
        self.results_tabs.currentChanged.connect(lambda: [p.schedule_refresh() for p in self.plots.values() if p.isVisible()])
        self.phenotype_source.currentIndexChanged.connect(self._refresh_types)
        self.sample.currentIndexChanged.connect(self._refresh_types)
        for widget in (self.sample, self.phenotype_source):
            widget.currentIndexChanged.connect(self.invalidate)
        for widget in (self.hop_range, self.cluster_count, self.seed):
            widget.valueChanged.connect(self.invalidate)
        self.populations.itemChanged.connect(self.invalidate)
        self.point_size.valueChanged.connect(self._refresh_display)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self._set_busy(False)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        reset_result_display(self)
        self.invalidate()
        self.dataset = dataset
        self.sample.clear()
        for sample in dataset.sample_values():
            self.sample.addItem(sample, sample)
        populate_phenotype_sources(self.phenotype_source, dataset)
        self._refresh_types()
        self._set_busy(False)
        self.status.setText("请选择 Sample 和参数后运行；固定 Delaunay 2D / No ROI，hop 为图步数。")

    def _refresh_types(self) -> None:
        if self.dataset is None:
            return
        column = str(self.phenotype_source.currentData() or "")
        frame = self.dataset.frame
        if column not in frame.columns:
            self.populations.clear()
            return
        sample_column = self.dataset.field_mapping.get("sample_id")
        if sample_column:
            frame = frame.loc[frame[sample_column].astype(str).eq(str(self.sample.currentData()))]
        populate_population_list(self.populations, replace(self.dataset, frame=frame), column,
                                 checked_values=set(population_values(frame, column)) if column else set())

    def analysis_config(self, *, sample_id: str | None = None) -> NeighborhoodInteractionConfig:
        if self.dataset is None:
            raise ValueError("Import data first.")
        sample = sample_id or self.sample.currentData()
        column = str(self.phenotype_source.currentData() or "")
        types = tuple(str(p.value) for p in selected_populations(self.populations, column))
        if not sample or not column or not types:
            raise ValueError("请选择 Sample、CellType 字段及参与类型。")
        return NeighborhoodInteractionConfig(graph=CellGraphConfig(
            sample_ids=(str(sample),), cell_type_column=column, participating_types=types),
            hop=self.hop_range.value(), n_clusters=self.cluster_count.value(), random_seed=self.seed.value(),
            point_size=self.point_size.value())

    def current_result(self) -> NeighborhoodInteractionResult | None:
        if self.result is not None:
            try:
                valid = (self.dataset is not None and self._result_token == input_token(self.dataset)
                         and self.analysis_config() == self._result_config)
            except (ValueError, KeyError, TypeError):
                valid = False
            if not valid:
                self.invalidate()
        return self.result

    def invalidate(self, *_args: object) -> None:
        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._generation += 1
        self.result = None
        self._result_token = None
        self._result_config = None
        if hasattr(self, "plots"):
            if clear_result_display(self):
                for widget in self.plots.values():
                    widget.canvas.figure.clear()
                    widget.toolbar.update()
                    widget.canvas.draw_idle()
                    widget.open_figure_button.set_figure_available(False)
            self.table_model.set_frame(pd.DataFrame())
            self._set_busy(False)
        self.result_invalidated.emit()

    def run(self) -> None:
        try:
            config = self.analysis_config()
        except (ValueError, TypeError) as error:
            self.status.setText(str(error))
            return
        self.invalidate()
        dataset, generation = self.dataset, self._generation
        token = input_token(dataset)
        self._pending_config = config

        def work(cancel, progress):
            result = run_neighborhood_interaction(dataset, config, cancel_event=cancel,
                progress=lambda v, m: progress(int(v * .75), m))
            figures = build_neighborhood_interaction_figures(result, cancel_event=cancel, keys=CLUSTER_FIGURES,
                progress=lambda v, m: progress(75 + int(v * .25), m))
            return generation, result, figures, token

        self._set_busy(True)
        self.progress.setValue(0)
        task = self.task_runner.submit(work)
        self.task = task

        def current():
            return self.task is task and generation == self._generation

        task.signals.result.connect(lambda value: self._complete(value) if current() else None)
        task.signals.progress.connect(lambda v, m: (self.progress.setValue(v), self.status.setText(m)) if current() else None)
        task.signals.error.connect(lambda message, trace: self.status.setText(f"分析失败：{message}") if current() else None)
        task.signals.cancelled.connect(lambda: self.status.setText("已取消；没有保存部分结果。") if current() else None)
        task.signals.finished.connect(lambda: self._finished() if current() else None)

    def _complete(self, value: object) -> None:
        generation, result, figures, token = value
        if generation != self._generation:
            return
        if self.dataset is None or token != input_token(self.dataset):
            self.invalidate()
            self.status.setText("数据内容已改变，请重新运行空间聚类分析。")
            return
        self.result = result
        self._result_token, self._result_config = token, self._pending_config
        for key, figure in figures.items():
            self.plots[key].set_figure(figure)
        self._refresh_table()
        self.status.setText(f"完成：{len(result.labels):,} 细胞 / {len(result.cluster_summary)} 个邻域类别。 " + " ".join(result.warnings))
        self.result_ready.emit(result)

    def _finished(self) -> None:
        self.task = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and self.dataset is not None)
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self.result is not None)
        self.main_parameters.setEnabled(not busy)

    def cancel(self) -> None:
        self.invalidate()
        self.status.setText("已请求取消；旧 Worker 的晚到结果不会保存。")

    def _refresh_table(self) -> None:
        if self.result is not None:
            result = self.result
            frame = (result.labels, result.features, result.cluster_summary)[self.table_selector.currentIndex()]
            self.table_model.set_frame(frame.head(5000))

    def _refresh_display(self) -> None:
        if defer_parameter_redraw(self):
            return
        if self.result is not None:
            parameters = deepcopy(self.result.parameters)
            parameters["display"]["point_size"] = self.point_size.value()
            parameters["config"]["point_size"] = self.point_size.value()
            self.result = replace(self.result, parameters=parameters)
            self._result_config = replace(self._result_config, point_size=self.point_size.value())
            from spatial_protein_app.visualization.neighborhood_interaction_plots import build_cluster_map
            self.plots["neighborhood_spatial"].set_figure(build_cluster_map(self.result))
            self.display_changed.emit(self.result)

    def export_results(self) -> None:
        if self.current_result() is None:
            return
        result = self.result
        self.export_coordinator.open(neighborhood_interaction_export_artifacts(result,
            build_neighborhood_interaction_figures(result, keys=CLUSTER_FIGURES), section="clustering"),
            default_prefix=timestamped_stem(result.parameters["sample_id"], "neighborhood_interaction"),
            default_folder=Path(result.parameters["source_path"]).parent / "exports")
