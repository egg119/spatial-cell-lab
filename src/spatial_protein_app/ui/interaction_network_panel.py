"""SOM Region Interaction Network analysis page."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event

import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.interaction_network import (
    RegionInteractionConfig,
    run_region_interaction_network,
)
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.interaction_network_results import InteractionNetworkResult
from spatial_protein_app.models.neighborhood_results import NeighborhoodResult
from spatial_protein_app.services.export_artifact_providers import (
    interaction_network_export_artifacts,
    neighborhood_interaction_export_artifacts,
)
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.deferred_results import clear_result_display, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.neighborhood_interaction_panel import NeighborhoodInteractionPanel
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import (
    coordinate_unit_label,
    make_combo_layout_compact,
    populate_phenotype_sources,
    populate_population_list,
    selected_populations,
)
from spatial_protein_app.ui.widgets.trspa_layout import ResultFlow
from spatial_protein_app.visualization.interaction_network_plots import build_interaction_figures
from spatial_protein_app.visualization.neighborhood_interaction_plots import NETWORK_FIGURES, build_neighborhood_interaction_figures

LOGGER = logging.getLogger("spatial_protein_app.ui.interaction_network")


class LegacyRegionInteractionPanel(QWidget):
    """Build composition-derived Regions and their radius-neighbor network off-thread."""

    result_ready = Signal(object)

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: InteractionNetworkResult | None = None
        self.existing_neighborhood: NeighborhoodResult | None = None
        self.task: CancellableTask | None = None
        self._dataset_generation = 0
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        self.analysis_mode = QComboBox()
        self.analysis_mode.addItem("邻域聚类与邻域邻接分析", "neighborhood")
        self.analysis_mode.addItem("旧版 Region / SOM（兼容入口）", "legacy")
        outer.addWidget(self.analysis_mode)
        self.neighborhood_panel = NeighborhoodInteractionPanel(self.task_runner)
        self.neighborhood_panel.result_ready.connect(self.result_ready.emit)
        outer.addWidget(self.neighborhood_panel, 1)
        self.legacy_page = QWidget()
        outer.addWidget(self.legacy_page, 1)
        root = QVBoxLayout(self.legacy_page)
        parameters = QGroupBox("Region Interaction Network parameters")
        grid = QGridLayout(parameters)
        self.sample = QComboBox()
        self.phenotype_source = QComboBox()
        self.populations = QListWidget()
        self.populations.setMaximumHeight(90)
        self.neighborhood_source = QComboBox()
        self.neighborhood_source.addItem("Use matching existing result, otherwise recalculate", "reuse_or_recalculate")
        self.neighborhood_source.addItem("Always recalculate", "recalculate")
        self.center_mode = QComboBox()
        self.center_mode.addItem("Grid-centered", "grid")
        self.center_mode.setEnabled(False)
        self.dimensions = QComboBox()
        self.dimensions.addItem("2D XY", "2d")
        self.dimensions.setEnabled(False)
        self.radius = QDoubleSpinBox()
        self.radius.setRange(1e-6, 1e9)
        self.radius.setDecimals(4)
        self.radius.setValue(50.0)
        self.grid_spacing = QDoubleSpinBox()
        self.grid_spacing.setRange(1e-6, 1e9)
        self.grid_spacing.setDecimals(4)
        self.grid_spacing.setValue(25.0)
        self.region_feature = QComboBox()
        self.region_feature.addItem("Composition", "composition")
        self.region_feature.setEnabled(False)
        self.region_algorithm = QComboBox()
        self.region_algorithm.addItem("SOM", "som")
        self.region_algorithm.setEnabled(False)
        self.region_number = QComboBox()
        self.region_number.addItem("Auto (Davies–Bouldin, K=1–24; K=1 recorded as N/A)", None)
        for region_count in range(2, 25):
            self.region_number.addItem(f"Manual: {region_count}", region_count)
        self.edge_threshold = QDoubleSpinBox()
        self.edge_threshold.setRange(0.0, 100.0)
        self.edge_threshold.setDecimals(4)
        self.edge_threshold.setValue(0.5)
        self.edge_threshold.setSuffix(" %")
        self.random_seed = QSpinBox()
        self.random_seed.setRange(0, 2_147_483_647)
        self.random_seed.setValue(42)
        for combo in (
            self.sample,
            self.phenotype_source,
            self.neighborhood_source,
            self.center_mode,
            self.dimensions,
            self.region_feature,
            self.region_algorithm,
            self.region_number,
        ):
            make_combo_layout_compact(combo)
        grid.addWidget(QLabel("Sample"), 0, 0)
        grid.addWidget(self.sample, 0, 1)
        grid.addWidget(QLabel("Phenotype source"), 1, 0)
        grid.addWidget(self.phenotype_source, 1, 1)
        grid.addWidget(QLabel("Populations"), 2, 0)
        grid.addWidget(self.populations, 2, 1, 3, 1)
        grid.addWidget(QLabel("Neighborhood source"), 5, 0)
        grid.addWidget(self.neighborhood_source, 5, 1)
        grid.addWidget(QLabel("Center mode"), 0, 2)
        grid.addWidget(self.center_mode, 0, 3)
        grid.addWidget(QLabel("Dimensions"), 1, 2)
        grid.addWidget(self.dimensions, 1, 3)
        grid.addWidget(QLabel("Radius"), 2, 2)
        grid.addWidget(self.radius, 2, 3)
        grid.addWidget(QLabel("Grid spacing"), 3, 2)
        grid.addWidget(self.grid_spacing, 3, 3)
        grid.addWidget(QLabel("Region feature"), 4, 2)
        grid.addWidget(self.region_feature, 4, 3)
        grid.addWidget(QLabel("Region clustering"), 5, 2)
        grid.addWidget(self.region_algorithm, 5, 3)
        grid.addWidget(QLabel("Region number"), 6, 0)
        grid.addWidget(self.region_number, 6, 1)
        grid.addWidget(QLabel("Edge threshold"), 6, 2)
        grid.addWidget(self.edge_threshold, 6, 3)
        grid.addWidget(QLabel("Random seed"), 7, 0)
        grid.addWidget(self.random_seed, 7, 1)
        root.addWidget(parameters)

        actions = QHBoxLayout()
        self.run_button = QPushButton("Run Analysis")
        self.cancel_button = QPushButton("Cancel")
        self.export_button = QPushButton("Export...")
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.export_button.setToolTip("Select Region Interaction files to export")
        self.progress = QProgressBar()
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("Import data to enable Region Interaction Network analysis.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.export_coordinator = ExportCoordinator(self.task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(
            lambda busy: self.export_button.setEnabled(not busy and self.result is not None)
        )

        self.results_tabs = QTabWidget()
        self.overview = QLabel("Run the analysis to view results.")
        self.overview.setWordWrap(True)
        overview_page = QWidget()
        overview_layout = QVBoxLayout(overview_page)
        overview_layout.addWidget(self.overview)
        overview_layout.addStretch(1)
        self.region_map = ResponsiveFigureWidget()
        self.db_plot = ResponsiveFigureWidget()
        self.matrix_plot = ResponsiveFigureWidget()
        self.network_plot = ResponsiveFigureWidget()
        self.assignment_model = DataFrameTableModel()
        self.summary_model = DataFrameTableModel()
        assignment_table = QTableView()
        assignment_table.setModel(self.assignment_model)
        summary_table = QTableView()
        summary_table.setModel(self.summary_model)
        region_tables = QTabWidget()
        region_tables.addTab(assignment_table, "Assignments")
        region_tables.addTab(summary_table, "Region summary")
        self.results_tabs.addTab(overview_page, "Overview")
        self.results_tabs.addTab(self.region_map, "Region map")
        self.results_tabs.addTab(self.db_plot, "Davies-Bouldin")
        self.results_tabs.addTab(self.matrix_plot, "Interaction matrix")
        self.results_tabs.addTab(self.network_plot, "Network")
        self.results_tabs.addTab(region_tables, "Region table")
        root.addWidget(self.results_tabs, 1)

        self.phenotype_source.currentIndexChanged.connect(self._refresh_populations)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.results_tabs.currentChanged.connect(self._refresh_visible_plot)
        self.analysis_mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

    def _mode_changed(self) -> None:
        legacy = self.analysis_mode.currentData() == "legacy"
        if self.task is not None:
            self.task.cancel()
            self.task = None
            self._dataset_generation += 1
            self._set_busy(False)
        if self.neighborhood_panel.task is not None:
            self.neighborhood_panel.cancel()
        else:
            self.neighborhood_panel.invalidate()
        self.legacy_page.setVisible(legacy)
        self.neighborhood_panel.setVisible(not legacy)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        """Replace data and invalidate tasks, cached neighborhoods, and results."""

        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._dataset_generation += 1
        self.dataset = dataset
        self.neighborhood_panel.set_dataset(dataset)
        self.result = None
        self.existing_neighborhood = None
        for widget in (self.region_map, self.db_plot, self.matrix_plot, self.network_plot):
            widget.canvas.figure.clear()
            widget.toolbar.update()
            widget.canvas.draw_idle()
            widget.open_figure_button.set_figure_available(False)
        self.overview.setText("Run the analysis to view results.")
        self.progress.setValue(0)
        self.sample.clear()
        for sample_id in dataset.sample_values():
            self.sample.addItem(sample_id, sample_id)
        populate_phenotype_sources(self.phenotype_source, dataset)
        self._refresh_populations()
        unit = coordinate_unit_label(dataset.coordinate_unit)
        self.radius.setSuffix(f" {unit}")
        self.grid_spacing.setSuffix(f" {unit}")
        self.assignment_model.set_frame(pd.DataFrame())
        self.summary_model.set_frame(pd.DataFrame())
        self._set_busy(False)
        self.status.setText("Select one sample and at least two populations, then click Run Analysis.")

    def set_existing_neighborhood_result(self, result: NeighborhoodResult) -> None:
        """Offer an immutable matching neighborhood result for optional reuse."""

        self.existing_neighborhood = result

    def _refresh_populations(self) -> None:
        if self.dataset is None:
            return
        column = str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() is not None else None
        populate_population_list(self.populations, self.dataset, column)

    def run(self) -> None:
        """Submit neighborhood preparation, SOM, adjacency, and plots to a worker."""

        if self.dataset is None:
            return
        population_source = (
            str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() is not None else None
        )
        populations = selected_populations(self.populations, population_source)
        if population_source is None or len(populations) < 2:
            self.status.setText("Select a phenotype source and at least two populations.")
            return
        config = RegionInteractionConfig(
            sample_id=str(self.sample.currentData()),
            population_source=population_source,
            populations=populations,
            radius=self.radius.value(),
            grid_spacing=self.grid_spacing.value(),
            random_seed=self.random_seed.value(),
            requested_region_number=self.region_number.currentData(),
            edge_threshold_pct=self.edge_threshold.value(),
            layout_seed=self.random_seed.value(),
            neighborhood_source=str(self.neighborhood_source.currentData()),
        )
        generation = self._dataset_generation
        dataset = self.dataset
        existing = self.existing_neighborhood

        def work(cancel: Event, progress: Callable[[int, str], None]) -> object:
            result = run_region_interaction_network(
                dataset,
                config,
                existing_neighborhood=existing,
                cancel_event=cancel,
                progress=progress,
            )
            if cancel.is_set():
                return generation, None, None
            figures = build_interaction_figures(result, coordinate_unit=dataset.coordinate_unit)
            return generation, result, figures

        self._set_busy(True)
        self.progress.setValue(0)
        task = self.task_runner.submit(work)
        self.task = task

        def is_current() -> bool:
            return generation == self._dataset_generation and self.task is task

        task.signals.result.connect(lambda value: self._task_complete(value) if is_current() else None)
        task.signals.error.connect(lambda message, traceback: self._task_error(message, traceback) if is_current() else None)
        task.signals.cancelled.connect(
            lambda: self.status.setText("Cancelled; no partial result was stored.") if is_current() else None
        )
        task.signals.progress.connect(lambda value, message: self._task_progress(value, message) if is_current() else None)
        task.signals.finished.connect(lambda: self._task_finished() if is_current() else None)

    def _task_complete(self, value: object) -> None:
        generation, result, figures = value
        if generation != self._dataset_generation or result is None:
            return
        self.result = result
        self.assignment_model.set_frame(result.region_assignments)
        self.summary_model.set_frame(result.region_summary)
        self.region_map.set_figure(figures["region_point_map"])
        self.db_plot.set_figure(figures["davies_bouldin"])
        self.matrix_plot.set_figure(figures["interaction_matrix"])
        self.network_plot.set_figure(figures["region_network"])
        row = result.summary.iloc[0]
        sizes = ", ".join(
            f"{region}: {count}" for region, count in result.parameters["region_sizes"].items()
        )
        warning_text = "<br>".join(result.warnings) if result.warnings else "None"
        self.overview.setText(
            f"<b>Sample:</b> {row['sample_id']} | <b>Populations:</b> {', '.join(result.parameters['populations'])}<br>"
            f"<b>Radius:</b> {result.parameters['radius']:g} | <b>Grid spacing:</b> "
            f"{result.parameters['grid_spacing']:g} | <b>Dimensions:</b> 2D XY<br>"
            f"<b>Neighborhoods:</b> {int(row['neighborhood_count']):,} | <b>Non-empty:</b> "
            f"{int(row['non_empty_neighborhoods']):,} | <b>R0 empty/unassigned:</b> "
            f"{int(row['empty_or_unassigned_neighborhoods']):,}<br>"
            f"<b>Region feature:</b> Composition | <b>Algorithm:</b> SOM | <b>Selected SOM K:</b> "
            f"{int(row['selected_region_number'])} | <b>Displayed labels:</b> {row['actual_region_labels']}<br>"
            f"<b>Region sizes:</b> {sizes}<br>"
            f"<b>Edge threshold:</b> {result.parameters['edge_threshold']:g}% | "
            f"<b>Interaction radius:</b> {result.parameters['interaction_radius']:g} | "
            "<b>Adjacency:</b> radius-neighbor local Region fractions<br>"
            "<b>Matrix direction:</b> columns are center Regions; rows are neighboring Regions<br>"
            f"<b>Neighborhood source:</b> {result.parameters['neighborhood_source']} | "
            f"<b>Warnings:</b> {warning_text}<br>"
            "This Region Interaction Network describes adjacency between tissue Regions derived from neighborhood "
            "composition. It does not prove direct biological cell-cell interaction."
        )
        self.results_tabs.setCurrentIndex(0)
        self.export_button.setEnabled(True)
        self.status.setText(
            f"Region Interaction Network complete: {len(result.region_assignments):,} neighborhoods, "
            f"{len(result.region_summary)} Regions."
        )
        self.result_ready.emit(result)

    def _task_error(self, message: str, traceback: str) -> None:
        LOGGER.error("Region Interaction Network failed: %s\n%s", message, traceback)
        self.status.setText(f"Region Interaction Network failed: {message}")

    def _task_progress(self, percent: int, message: str) -> None:
        self.progress.setValue(percent)
        self.status.setText(message)

    def _task_finished(self) -> None:
        self._set_busy(False)
        self.task = None

    def _set_busy(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and self.dataset is not None)
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self.result is not None)

    def cancel(self) -> None:
        """Request cooperative cancellation of the current worker."""

        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; the current numerical operation will finish safely.")

    def export_results(self) -> None:
        """Open the shared selective Export Results dialog."""

        if self.result is None or self.dataset is None:
            return
        result = self.result
        coordinate_unit = self.dataset.coordinate_unit
        figures = build_interaction_figures(result, coordinate_unit=coordinate_unit)
        artifacts = interaction_network_export_artifacts(result, figures)
        self.export_coordinator.open(
            artifacts,
            default_prefix=timestamped_stem(str(result.parameters["sample"]), "interaction_network"),
            default_folder=Path(self.dataset.source_path).parent / "exports",
        )

    def _refresh_visible_plot(self, _index: int) -> None:
        for widget in (self.region_map, self.db_plot, self.matrix_plot, self.network_plot):
            if widget.isVisible():
                widget.schedule_refresh()


class InteractionNetworkPanel(QWidget):
    """M4R 6.4: only present the current, frozen 5.2 result; no scientific controls."""

    result_ready = Signal(object)
    result_invalidated = Signal()
    prerequisite_text = "需先进行空间聚类分析后才可进行本模块。"

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.source_panel: NeighborhoodInteractionPanel | None = None
        self.dataset: SpatialDataset | None = None
        self.result = None
        self.task: CancellableTask | None = None
        self._generation = 0
        root = QVBoxLayout(self)
        root.addWidget(QLabel(self.prerequisite_text))
        actions = QHBoxLayout()
        self.run_button, self.cancel_button, self.export_button = (QPushButton(t) for t in ("确认 / 查看结果", "Cancel", "Export..."))
        self.progress = QProgressBar()
        for widget in (self.run_button, self.cancel_button, self.export_button, self.progress):
            actions.addWidget(widget)
        root.addLayout(actions)
        self.status = QLabel(self.prerequisite_text)
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.results_tabs = ResultFlow()
        self.plots = {}
        for key, title in zip(NETWORK_FIGURES, ("邻接矩阵", "Neighborhood 网络", "CellType 网络"), strict=True):
            widget = ResponsiveFigureWidget()
            self.plots[key] = widget
            self.results_tabs.addTab(widget, title)
        self.table_model = DataFrameTableModel()
        table = QTableView()
        table.setModel(self.table_model)
        self.results_tabs.addTab(table, "邻接统计表")
        root.addWidget(self.results_tabs, 1)
        self.export_coordinator = ExportCoordinator(task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(
            lambda busy: self.export_button.setEnabled(not busy and self.result is not None))
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.invalidate()

    def set_source(self, source: NeighborhoodInteractionPanel) -> None:
        self.source_panel = source
        source.result_invalidated.connect(self.invalidate)
        source.result_ready.connect(self._available)
        source.display_changed.connect(self._display_changed)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        self.dataset = dataset
        reset_result_display(self)
        self.invalidate()

    def invalidate(self) -> None:
        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._generation += 1
        self.result = None
        if clear_result_display(self):
            for widget in self.plots.values():
                widget.canvas.figure.clear()
                widget.canvas.draw_idle()
                widget.open_figure_button.set_figure_available(False)
        if hasattr(self, "deferred_display"):
            self.deferred_display.invalidated()
        self.table_model.set_frame(pd.DataFrame())
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.status.clear()  # The permanent prerequisite label already says this once.
        self.result_invalidated.emit()

    def _available(self, _result: object) -> None:
        self.invalidate()
        self.run_button.setEnabled(True)
        self.status.setText("空间聚类结果已就绪；确认后只生成图像，不重新计算图、hop 或聚类。")

    def cancel(self) -> None:
        if self._source_result() is not None:
            self._available(self._source_result())
        else:
            self.invalidate()

    def _display_changed(self, result: object) -> None:
        if self.task is not None:
            self._available(result)
        elif self.result is not None:
            self.result = result
            self.result_ready.emit(result)

    def _source_result(self):
        if self.source_panel is None or self.source_panel.dataset is not self.dataset:
            return None
        return self.source_panel.current_result()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._source_result() is None:
            self.invalidate()

    def run(self) -> None:
        result = self._source_result()
        self.invalidate()
        if result is None:
            return
        generation = self._generation
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)

        def work(cancel, progress):
            figures = build_neighborhood_interaction_figures(result, keys=NETWORK_FIGURES, cancel_event=cancel, progress=progress)
            return result, figures

        task = self.task_runner.submit(work)
        self.task = task

        def current():
            return self.task is task and generation == self._generation and self._source_result() is result

        def complete(value):
            if not current():
                return
            self.result, figures = value
            for key, figure in figures.items():
                self.plots[key].set_figure(figure)
            table = pd.concat([result.neighborhood_adjacency.pairs.assign(kind="Neighborhood"),
                               result.celltype_adjacency.pairs.assign(kind="CellType")], ignore_index=True)
            self.table_model.set_frame(table)
            self.status.setText("完成：复用当前 5.2 的同一份 Result；描述性邻接分数，非显著性检验。")
            self.result_ready.emit(result)

        def finish():
            if not current():
                return
            self.task = None
            self.run_button.setEnabled(True)
            self.cancel_button.setEnabled(False)
            self.export_button.setEnabled(self.result is not None)

        task.signals.result.connect(complete)
        task.signals.progress.connect(lambda v, m: (self.progress.setValue(v), self.status.setText(m)) if current() else None)
        task.signals.error.connect(lambda message, trace: self.status.setText(message) if current() else None)
        task.signals.finished.connect(finish)

    def export_results(self) -> None:
        if self.result is None or self.result is not self._source_result():
            self.invalidate()
            return
        result = self.result
        artifacts = neighborhood_interaction_export_artifacts(result,
            build_neighborhood_interaction_figures(result, keys=NETWORK_FIGURES), section="adjacency")
        self.export_coordinator.open(artifacts,
            default_prefix=timestamped_stem(result.parameters["sample_id"], "neighborhood_adjacency"),
            default_folder=Path(result.parameters["source_path"]).parent / "exports")
