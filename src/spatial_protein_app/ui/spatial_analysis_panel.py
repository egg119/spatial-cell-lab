"""Formal spatial-analysis container plus retained developer validation hooks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from html import escape
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.nearest_neighbor import NearestNeighborConfig, run_nearest_neighbor
from spatial_protein_app.analysis.populations import PopulationDefinition, phenotype_columns
from spatial_protein_app.analysis.validation import ComparisonConfig, compare_with_cytomap
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.spatial_results import NearestNeighborResult, ValidationComparisonResult
from spatial_protein_app.services.export_artifact_providers import nearest_export_artifacts
from spatial_protein_app.services.export_service import (
    export_spatial_validation_result,
    export_validation_comparison,
    timestamped_stem,
)
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.cell_density_panel import CellDensityPanel
from spatial_protein_app.ui.colocalization_panel import ColocalizationPanel
from spatial_protein_app.ui.deferred_results import clear_result_display, defer_parameter_redraw, reset_result_display
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.interaction_network_panel import InteractionNetworkPanel
from spatial_protein_app.ui.point_pattern_panel import PointPatternPanel
from spatial_protein_app.ui.spatial_colocalization_panel import SpatialColocalizationIndexPanel
from spatial_protein_app.ui.tumor_boundary_panel import TumorImmuneBoundaryPanel
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.figure_gallery import FigureGallery
from spatial_protein_app.ui.widgets.population_multiselect import CellTypeSingleSelect, PopulationMultiSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import (
    make_combo_layout_compact,
    populate_population_combo,
    populate_population_list,
    selected_populations,
)
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.cytomap_style import get_cytomap_norm
from spatial_protein_app.visualization.spatial_proximity_plots import (
    build_nearest_density_plot,
    build_nearest_neighbor_figures,
)

LOGGER = logging.getLogger("spatial_protein_app.ui.spatial_analysis")


class ProximityPanelBase(QWidget):
    """Shared source/target/sample controls and result/validation views."""

    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(
        self,
        task_runner: TaskRunner,
        parent: QWidget | None = None,
        *,
        developer_validation: bool = False,
        card_native: bool = False,
    ) -> None:
        super().__init__(parent)
        self.developer_validation = developer_validation
        self.card_native = card_native
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.task: CancellableTask | None = None
        self._dataset_generation = 0
        self.result: NearestNeighborResult | None = None
        self.comparison: ValidationComparisonResult | None = None
        root = QVBoxLayout(self)
        parameters = QGroupBox("Parameters")
        grid = ParameterGrid(parameters, native=card_native)
        self.samples = QListWidget()
        self.samples.setMaximumHeight(90)
        self.samples.setMaximumWidth(180)
        self.phenotype_source = QComboBox()
        self.refresh_phenotypes_button = QPushButton("Refresh")
        self.refresh_phenotypes_button.setToolTip("Refresh phenotype sources, including new K-means result columns")
        self.source_population = CellTypeSingleSelect()
        if card_native:
            self.source_populations = PopulationMultiSelect(parameters, selection_label="细胞类型 A")
            self.pair_results: tuple[NearestNeighborResult, ...] = ()
        self.target_population = CellTypeSingleSelect()
        self.dimensions = QComboBox()
        self.dimensions.addItem("3D XYZ", "3d")
        self.dimensions.addItem("2D XY", "2d")
        for combo in (self.phenotype_source, self.source_population, self.target_population, self.dimensions):
            make_combo_layout_compact(combo)
        self.compatibility = QCheckBox("CytoMAP compatibility mode")
        self.compatibility.setChecked(developer_validation)
        grid.addWidget(QLabel("Samples"), 0, 0)
        grid.addWidget(self.samples, 1, 0, 4, 1)
        grid.addWidget(QLabel("Cell type"), 0, 1)
        grid.addWidget(self.phenotype_source, 0, 2)
        grid.addWidget(self.refresh_phenotypes_button, 0, 3)
        grid.addWidget(QLabel("Cell type A (Source)"), 1, 1)
        grid.addWidget(self.source_population, 1, 2, 1, 2)
        grid.addWidget(QLabel("Cell type B (Target)"), 2, 1)
        grid.addWidget(self.target_population, 2, 2, 1, 2)
        grid.addWidget(QLabel("Dimensions"), 3, 1)
        grid.addWidget(self.dimensions, 3, 2, 1, 2)
        if developer_validation:
            grid.addWidget(self.compatibility, 4, 1, 1, 2)
        else:
            self.dimensions.setCurrentIndex(self.dimensions.findData("2d"))
            self.compatibility.setVisible(False)
        self.extra_parameter_row = 5 if developer_validation else 4
        root.addWidget(parameters)
        self.parameter_grid = grid

        controls = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.cancel_button = QPushButton("Cancel")
        self.formal_export_button = QPushButton("Export...")
        self.formal_export_button.setToolTip("Select nearest-neighbor files to export")
        self.cancel_button.setEnabled(False)
        self.formal_export_button.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        controls.addWidget(self.run_button)
        controls.addWidget(self.cancel_button)
        controls.addWidget(self.formal_export_button)
        controls.addWidget(self.progress, 1)
        root.addLayout(controls)
        self.status = QLabel("Import data to enable spatial analysis.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.export_coordinator = ExportCoordinator(self.task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(
            lambda busy: self.formal_export_button.setEnabled(
                not busy and isinstance(self.result, NearestNeighborResult)
            )
        )

        self.results_tabs = ResultFlow()
        self.overview = QLabel("Run the analysis to view results.")
        self.overview.setWordWrap(True)
        overview_page = QWidget()
        overview_layout = QVBoxLayout(overview_page)
        overview_layout.addWidget(self.overview)
        overview_layout.addStretch(1)
        self.table_model = DataFrameTableModel()
        self.table = QTableView()
        self.table.setModel(self.table_model)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(False)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        self.table_note = QLabel("The table is lazy-loaded; the complete export contains every row at float64 precision.")
        self.table_note.setWordWrap(True)
        table_layout.addWidget(self.table_note)
        table_layout.addWidget(self.table, 1)
        if card_native:
            self.spatial_gallery = FigureGallery(self.results_tabs)
            self.spatial_plot = self.spatial_gallery.first_plot()
        else:
            self.spatial_plot = ResponsiveFigureWidget()
        self.results_tabs.addTab(overview_page, "Overview")
        self.results_tabs.addTab(table_page, "Table")
        self._add_analysis_plot_tabs()
        self.results_tabs.addTab(self.spatial_gallery if card_native else self.spatial_plot, "Spatial map")
        self.validation_page = self._build_validation_page()
        if developer_validation:
            self.results_tabs.addTab(self.validation_page, "Validation")
        self.results_tabs.currentChanged.connect(self._result_tab_changed)
        root.addWidget(self.results_tabs, 1)

        self.phenotype_source.currentIndexChanged.connect(self._populate_population_boxes)
        self.samples.itemChanged.connect(self._populate_population_boxes)
        self.refresh_phenotypes_button.clicked.connect(self.refresh_phenotypes)
        self.cancel_button.clicked.connect(self.cancel)
        self.formal_export_button.clicked.connect(self.export_result)
        self.export_button.clicked.connect(self.export_validation)
        self.compare_button.clicked.connect(self.compare_with_export)
        self.export_comparison_button.clicked.connect(self.export_comparison)

    def _add_analysis_plot_tabs(self) -> None:
        """Allow a subclass to insert plots before the shared spatial map."""

    def _build_validation_page(self) -> QWidget:
        page = QWidget(self)
        page.hide()
        layout = QVBoxLayout(page)
        explanation = QLabel(
            "Validation compares raw numerical values, not screenshots. Float results use absolute/relative tolerance; "
            "integer local counts must match exactly. Rows are matched by cell ID first, then by coordinates."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        tolerance_row = QHBoxLayout()
        self.absolute_tolerance = QDoubleSpinBox()
        self.absolute_tolerance.setDecimals(10)
        self.absolute_tolerance.setRange(0.0, 1.0)
        self.absolute_tolerance.setValue(1e-6)
        self.relative_tolerance = QDoubleSpinBox()
        self.relative_tolerance.setDecimals(10)
        self.relative_tolerance.setRange(0.0, 1.0)
        self.relative_tolerance.setValue(1e-6)
        tolerance_row.addWidget(QLabel("Absolute tolerance"))
        tolerance_row.addWidget(self.absolute_tolerance)
        tolerance_row.addWidget(QLabel("Relative tolerance"))
        tolerance_row.addWidget(self.relative_tolerance)
        layout.addLayout(tolerance_row)
        buttons = QHBoxLayout()
        self.export_button = QPushButton("Export validation CSV/JSON")
        self.compare_button = QPushButton("Compare with CytoMAP export…")
        self.export_comparison_button = QPushButton("Export comparison")
        self.export_button.setEnabled(False)
        self.formal_export_button.setEnabled(False)
        self.compare_button.setEnabled(False)
        self.export_comparison_button.setEnabled(False)
        buttons.addWidget(self.export_button)
        buttons.addWidget(self.compare_button)
        buttons.addWidget(self.export_comparison_button)
        layout.addLayout(buttons)
        self.validation_summary = QLabel("No comparison has been run.")
        self.validation_summary.setWordWrap(True)
        layout.addWidget(self.validation_summary)
        layout.addStretch(1)
        return page

    def set_dataset(self, dataset: SpatialDataset) -> None:
        """Populate sample and phenotype selectors without running an analysis."""

        reset_result_display(self)

        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._dataset_generation += 1
        self.dataset = dataset
        self.result = None
        self.comparison = None
        for widget in (self.distribution_plot, self.spatial_plot):
            widget.canvas.figure.clear()
            widget.toolbar.update()
            widget.canvas.draw_idle()
            widget.open_figure_button.set_figure_available(False)
        self.progress.setValue(0)
        self.cancel_button.setEnabled(False)
        self.table_model.set_frame(pd.DataFrame())
        self.overview.setText("Run the analysis to view results.")
        self.validation_summary.setText("No comparison has been run.")
        self.export_button.setEnabled(False)
        self.formal_export_button.setEnabled(False)
        self.compare_button.setEnabled(False)
        self.export_comparison_button.setEnabled(False)
        self.samples.clear()
        for sample in dataset.sample_values():
            item = QListWidgetItem(sample)
            item.setData(Qt.ItemDataRole.UserRole, sample)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.samples.addItem(item)
        self.refresh_phenotypes()
        self.run_button.setEnabled(True)
        self.status.setText("Select a phenotype source, directed populations, samples, and dimensions; then click Run.")

    def refresh_phenotypes(self) -> None:
        """Discover imported categorical fields and newly created K-means columns."""

        self.phenotype_source.blockSignals(True)
        self.phenotype_source.clear()
        if self.dataset is not None:
            for column in phenotype_columns(self.dataset):
                self.phenotype_source.addItem(column, column)
        self.phenotype_source.setCurrentIndex(0 if self.phenotype_source.count() else -1)
        self.phenotype_source.blockSignals(False)
        self._populate_population_boxes()

    def _populate_population_boxes(self) -> None:
        if self.dataset is None or not self.phenotype_source.currentData():
            for box in (self.source_population, self.target_population):
                box.clear()
                box.addItem("All cells", None)
            return
        column = str(self.phenotype_source.currentData())
        frame = self.dataset.frame
        mapping = self.dataset.field_mapping.get("sample_id")
        if mapping:
            frame = frame.loc[frame[mapping].astype(str).isin(self._selected_samples())]
        for box in (self.source_population, self.target_population):
            populate_population_combo(box, replace(self.dataset, frame=frame), column)
        if hasattr(self, "source_populations"):
            current = {p.value for p in selected_populations(self.source_populations, column)}
            populate_population_list(self.source_populations, replace(self.dataset, frame=frame), column, checked_values=current)
            if not current and self.source_populations.count():
                self.source_populations.item(0).setCheckState(Qt.CheckState.Checked)

    def _population(self, box: QComboBox) -> PopulationDefinition:
        if box.currentIndex() < 0:
            raise ValueError("请选择一个细胞类型；清空选择不等于 All cells。")
        column = str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() is not None else None
        value = box.currentData()
        return PopulationDefinition(column, value) if value is not None else PopulationDefinition()

    def _selected_samples(self) -> list[str]:
        return [
            str(self.samples.item(index).data(Qt.ItemDataRole.UserRole))
            for index in range(self.samples.count())
            if self.samples.item(index).checkState() == Qt.CheckState.Checked
        ]

    def _analysis_mode(self) -> str:
        if not self.developer_validation:
            return "normal"
        return "cytomap_compatibility" if self.compatibility.isChecked() else "normal"

    def _start_task(self, work: Callable[[Event, Callable[[int, str], None]], object]) -> None:
        self._set_busy(True)
        self.progress.setValue(0)
        generation = self._dataset_generation
        pool = getattr(self.task_runner, "pool", None)
        task = CancellableTask(work) if pool is not None else self.task_runner.submit(work)
        self.task = task

        def is_current() -> bool:
            return generation == self._dataset_generation and self.task is task

        task.signals.result.connect(lambda value: self._task_complete(value) if is_current() else None)
        task.signals.error.connect(lambda message, traceback: self._task_error(message, traceback) if is_current() else None)
        task.signals.cancelled.connect(
            lambda: self.status.setText("Analysis cancelled; no partial result was stored.") if is_current() else None
        )
        task.signals.progress.connect(lambda value, message: self._task_progress(value, message) if is_current() else None)
        task.signals.finished.connect(lambda: self._task_finished() if is_current() else None)
        if pool is not None:
            pool.start(task)

    def _task_complete(self, value: object) -> None:
        raise NotImplementedError

    def _task_error(self, message: str, traceback: str) -> None:
        LOGGER.error("Spatial analysis failed: %s\n%s", message, traceback)
        self.status.setText(f"Analysis failed: {message}")

    def _task_progress(self, value: int, message: str) -> None:
        self.progress.setValue(value)
        self.status.setText(message)

    def _task_finished(self) -> None:
        self._set_busy(False)
        self.task = None

    def _set_busy(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and self.dataset is not None)
        self.cancel_button.setEnabled(busy)
        self.compare_button.setEnabled(not busy and self.result is not None)
        self.formal_export_button.setEnabled(not busy and self.result is not None)

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; the current cKDTree call will finish safely.")

    def _apply_result(self, result: NearestNeighborResult) -> None:
        self.result = result
        self.comparison = None
        self.table_model.set_frame(result.table)
        self.table.resizeColumnsToContents()
        summary = result.summary.iloc[0].to_dict()
        warning_text = "<br>".join(result.warnings) if result.warnings else "None"
        self.overview.setText(
            "<b>Directed analysis:</b> "
            f"{result.parameters['source_population']} → {result.parameters['target_population']}<br>"
            f"<b>Rows:</b> {len(result.table):,}<br>"
            f"<b>Mode:</b> {result.parameters['analysis_mode']} | <b>Dimensions:</b> {result.parameters['dimension_mode']}<br>"
            f"<b>Summary:</b> {summary}<br><b>Warnings:</b> {warning_text}<br>"
            "Spatial proximity is an association measure and does not establish biological causality."
        )
        self.export_button.setEnabled(True)
        self.formal_export_button.setEnabled(True)
        self.compare_button.setEnabled(True)
        self.export_comparison_button.setEnabled(False)
        self.validation_summary.setText("No comparison has been run for this result.")
        self.results_tabs.setCurrentIndex(0)
        self.result_ready.emit(result)

    def export_result(self) -> None:
        """Open the shared selective Export Results dialog for nearest-neighbor output."""

        if not isinstance(self.result, NearestNeighborResult):
            return
        result = self.result
        sample_label = "+".join(str(value) for value in result.parameters.get("sample_ids", [])) or "selected_samples"
        artifacts = nearest_export_artifacts(
            result, build_nearest_neighbor_figures(result),
        )
        default_folder = Path(self.dataset.source_path).parent / "exports" if self.dataset else Path.cwd() / "exports"
        self.export_coordinator.open(
            artifacts,
            default_prefix=timestamped_stem(sample_label, "nearest_neighbor"),
            default_folder=default_folder,
        )

    def export_validation(self) -> None:
        if self.result is None:
            return
        directory = QFileDialog.getExistingDirectory(self, "Export validation data")
        if not directory:
            return
        paths = export_spatial_validation_result(self.result, Path(directory))
        self.status.setText(f"Exported validation data to {next(iter(paths.values())).parent}")

    def compare_with_export(self) -> None:
        if self.result is None:
            return
        filename, _ = QFileDialog.getOpenFileName(self, "Select CytoMAP CSV export", filter="CSV files (*.csv)")
        if not filename:
            return
        try:
            headers = pd.read_csv(filename, nrows=0).columns.tolist()
        except Exception as error:
            QMessageBox.critical(self, "Comparison", f"Could not read CytoMAP CSV: {error}")
            return
        column, accepted = QInputDialog.getItem(self, "CytoMAP value column", "Compare against:", headers, 0, False)
        if not accepted or not column:
            return
        result = self.result
        config = ComparisonConfig(
            self._value_column(),
            str(column),
            integer_values=self._integer_comparison(),
            absolute_tolerance=self.absolute_tolerance.value(),
            relative_tolerance=self.relative_tolerance.value(),
        )

        def work(_cancel: Event, progress: Callable[[int, str], None]) -> object:
            progress(10, "Reading CytoMAP validation table")
            cytomap = pd.read_csv(filename, low_memory=False)
            progress(40, "Matching rows and comparing values")
            comparison = compare_with_cytomap(result.table, cytomap, config)
            progress(100, "Comparison complete")
            return comparison

        self._set_busy(True)
        self.task = self.task_runner.submit(work)
        self.task.signals.result.connect(self._comparison_complete)
        self.task.signals.error.connect(self._task_error)
        self.task.signals.progress.connect(self._task_progress)
        self.task.signals.finished.connect(self._task_finished)

    def _comparison_complete(self, value: object) -> None:
        comparison = value
        self.comparison = comparison
        summary = comparison.summary
        self.validation_summary.setText(
            f"<b>Status: {summary['status']}</b><br>"
            f"Matched/comparable: {summary['rows_compared']:,} / {summary['rows_in_ours']:,}<br>"
            f"Exact matches: {summary['exact_matches']:,}<br>"
            f"Within tolerance: {summary['matches_within_tolerance']:,}<br>"
            f"Mismatches: {summary['mismatches']:,}<br>"
            f"Maximum absolute difference: {summary['maximum_absolute_difference']}<br>"
            f"Mean absolute difference: {summary['mean_absolute_difference']}<br>"
            f"Match strategy: {summary['match_strategy']}"
        )
        self.export_comparison_button.setEnabled(True)

    def export_comparison(self) -> None:
        if self.comparison is None:
            return
        directory = QFileDialog.getExistingDirectory(self, "Export comparison")
        if not directory:
            return
        paths = export_validation_comparison(self.comparison, Path(directory))
        self.status.setText(f"Exported comparison to {next(iter(paths.values())).parent}")

    def _value_column(self) -> str:
        raise NotImplementedError

    def _distance_log_x(self) -> bool:
        """Return the display scale used by a distance-distribution subclass."""

        return False

    def _integer_comparison(self) -> bool:
        return False

    def _result_tab_changed(self, _index: int) -> None:
        for plot in self.findChildren(ResponsiveFigureWidget):
            if plot.isVisible():
                plot.schedule_refresh()


class NearestNeighborPanel(ProximityPanelBase):
    """Directed nearest-target analysis with distribution and spatial result tabs."""

    def _add_analysis_plot_tabs(self) -> None:
        self.distribution_page = QWidget()
        if self.card_native:
            self.distribution_gallery = FigureGallery(self.distribution_page, columns=1, plot_height=740)
            self.distribution_plot = self.distribution_gallery.first_plot()
        else:
            self.distribution_plot = ResponsiveFigureWidget()
        distribution_layout = QVBoxLayout(self.distribution_page)
        self.nearest_summary = QLabel("Run the analysis to view the full-data summary.")
        self.nearest_summary.setWordWrap(True)
        distribution_layout.addWidget(self.nearest_summary)
        self.log_distance_axis = QCheckBox("Log X axis / 横轴取 log")
        self.log_distance_axis.toggled.connect(self._refresh_distance_display)
        distribution_layout.addWidget(self.log_distance_axis)
        distribution_layout.addWidget(self.distribution_gallery if self.card_native else self.distribution_plot, 1)
        self.results_tabs.addTab(self.distribution_page, "距离分布曲线与柱状图")

    def __init__(
        self,
        task_runner: TaskRunner,
        parent: QWidget | None = None,
        *,
        developer_validation: bool = False,
        card_native: bool = False,
    ) -> None:
        super().__init__(task_runner, parent, developer_validation=developer_validation, card_native=card_native)
        self.run_button.setText("Run")
        self.run_button.setToolTip("Run nearest-neighbor analysis")
        self.run_button.clicked.connect(self.run)
        self.marker_size = QDoubleSpinBox()
        self.marker_size.setRange(.1, 1000.)
        self.marker_size.setValue(5.)
        self.marker_size.setToolTip("Scatter marker area in pt²; display only, not nearest distance or cell diameter.")
        self.display_clipping = QCheckBox("Legacy distance-colour export: 1–99% display clipping")
        self.display_clipping.setChecked(True)
        grid = self.parameter_grid
        grid.addWidget(QLabel("Cell point size (pt²)"), self.extra_parameter_row, 0)
        grid.addWidget(self.marker_size, self.extra_parameter_row, 1)
        grid.addWidget(self.display_clipping, self.extra_parameter_row + 1, 0, 1, 4)
        if card_native:
            grid.finish([("细胞类型 A（来源）", self.source_populations), ("最近的细胞类型 B", self.target_population),
                ("细胞点面积（仅显示）", self.marker_size), ("样本", self.samples), ("CellType 字段", self.phenotype_source),
                ("维度", self.dimensions), ("旧距离色图显示裁切", self.display_clipping)])
            self.enable_multi_source()
        self.display_clipping.toggled.connect(self._refresh_color_display)

    def _distance_log_x(self) -> bool:
        return self.log_distance_axis.isChecked()

    def enable_multi_source(self) -> None:
        """UI scheduling only: every A keeps an independent formal Result."""
        if not self.card_native:
            raise ValueError("Multi-source presentation must be selected at construction")
        self.spatial_plot.hide()
        self.distribution_plot.hide()
        self.source_population.hide()
        self.source_populations.itemChanged.connect(self._invalidate_multi_selection)
        for combo in (self.target_population, self.phenotype_source, self.dimensions):
            combo.currentIndexChanged.connect(self._invalidate_multi_selection)
        self.samples.itemChanged.connect(self._invalidate_multi_selection)
        self.marker_size.valueChanged.connect(self._invalidate_multi_selection)

    def _invalidate_multi_selection(self, *_args) -> None:
        if not hasattr(self, "pair_results"):
            return
        self._dataset_generation += 1
        if self.task is not None:
            self.task.cancel()
        self.task = None
        self.pair_results = ()
        self.result = None
        if clear_result_display(self):
            self.spatial_gallery.clear()
            self.distribution_gallery.clear()
            self.nearest_summary.setText("细胞类型 A 到最近 B 的平均距离：请确认运行。")
        self.table_model.set_frame(pd.DataFrame())
        self._set_busy(False)
        self.status.setText("参数或数据已改变，旧结果及导出已失效。")
        self.result_invalidated.emit()

    def analysis_configs(self, *, sample_id: str | None = None) -> tuple[NearestNeighborConfig, ...]:
        if not hasattr(self, "source_populations"):
            return (self.analysis_config(sample_id=sample_id),)
        populations = selected_populations(self.source_populations, self.phenotype_source.currentData())
        if not populations:
            raise ValueError("请至少选择一种来源细胞类型 A。")
        samples = [sample_id] if sample_id is not None else self._selected_samples()
        if not samples:
            raise ValueError("Select at least one sample.")
        base = NearestNeighborConfig(populations[0], self._population(self.target_population), sample_ids=samples,
            dimensions=str(self.dimensions.currentData()), mode=self._analysis_mode(), exclude_self=True,
            marker_size=self.marker_size.value(), log_x=self._distance_log_x(), display_clipping=self.display_clipping.isChecked())
        return tuple(replace(base, source_population=population) for population in populations)

    def _refresh_distance_display(self) -> None:
        """Redraw the distribution only; measured distances remain unchanged."""

        if defer_parameter_redraw(self):
            return

        if not isinstance(self.result, NearestNeighborResult):
            return
        if getattr(self, "pair_results", ()):
            for result in self.pair_results:
                result.parameters["distance_display_xscale"] = "log" if self._distance_log_x() else "linear"
            self.distribution_gallery.set_figures([build_nearest_density_plot(result) for result in self.pair_results])
            return
        log_x = self._distance_log_x()
        self.result.parameters["distance_display_xscale"] = "log" if log_x else "linear"
        self.distribution_plot.set_figure(build_nearest_density_plot(self.result))

    def _refresh_color_display(self) -> None:
        if defer_parameter_redraw(self):
            return
        """Adjust only the completed map's normalization and export metadata."""
        if self.result is None:
            return
        values = pd.to_numeric(self.result.table["nearest_distance"], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            return
        clipping = self.display_clipping.isChecked()
        norm = get_cytomap_norm(values, zero_based=True)
        if clipping:
            lower, upper = np.percentile(values, [1, 99])
            norm = get_cytomap_norm(values, vmin=float(lower), vmax=float(upper))
        if self.spatial_plot.canvas.figure.axes and self.spatial_plot.canvas.figure.axes[0].collections:
            artist = self.spatial_plot.canvas.figure.axes[0].collections[0]
            if artist.get_array() is not None:  # Legacy scalar map only, never recolour categorical nearest pairs.
                artist.set_norm(norm)
                self.spatial_plot.schedule_refresh()
        self.result.parameters.update({"display_clipping_1_99": clipping,
                                       "color_vmin": float(norm.vmin), "color_vmax": float(norm.vmax)})

    def analysis_config(self, *, sample_id: str | None = None) -> NearestNeighborConfig:
        samples = [sample_id] if sample_id is not None else self._selected_samples()
        if not samples:
            raise ValueError("Select at least one sample.")
        return NearestNeighborConfig(
            self._population(self.source_population),
            self._population(self.target_population),
            sample_ids=samples,
            dimensions=str(self.dimensions.currentData()),
            mode=self._analysis_mode(),
            exclude_self=True,
            marker_size=self.marker_size.value(), log_x=self._distance_log_x(), display_clipping=self.display_clipping.isChecked(),
        )

    def set_dataset(self, dataset: SpatialDataset) -> None:
        super().set_dataset(dataset)
        self._invalidate_multi_selection()
        self.nearest_summary.setText("Run the analysis to view the full-data summary.")

    def run(self) -> None:
        if self.dataset is None:
            return
        try:
            configs = self.analysis_configs()
        except ValueError as error:
            self.status.setText(str(error))
            return
        dataset = replace(self.dataset, frame=self.dataset.frame.copy(deep=True))
        multi = hasattr(self, "source_populations")
        if multi:
            from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
            self._run_input_token = input_token(self.dataset)

        def work(cancel: Event, progress: Callable[[int, str], None]) -> object:
            outputs = []
            for index, config in enumerate(configs):
                if cancel.is_set():
                    return None
                result = run_nearest_neighbor(dataset, config, cancel_event=cancel,
                    progress=lambda value, message, part=index: progress(int((part * 100 + value) / len(configs)), message))
                if cancel.is_set():
                    return None
                figures = build_nearest_neighbor_figures(result)
                outputs.append((result, figures["nearest_density"], figures["nearest_connections"]))
            return outputs if multi else outputs[0]

        self._start_task(work)

    def _task_complete(self, value: object) -> None:
        if value is None:
            return
        if hasattr(self, "source_populations"):
            from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
            if input_token(self.dataset) != self._run_input_token:
                self._invalidate_multi_selection()
                self.status.setText("数据内容已改变，晚到的结果已丢弃，请重新确认运行。")
                return
        if isinstance(value, list):
            if not value:
                return
            self.pair_results = tuple(item[0] for item in value)
            self._apply_result(self.pair_results[0])
            from spatial_protein_app.ui.selection_figures import nearest_selection_map
            self.spatial_gallery.set_figures([nearest_selection_map(self.pair_results)])
            self.distribution_gallery.set_figures([item[1] for item in value])
            summary = pd.concat([result.sample_summary for result in self.pair_results], ignore_index=True)
            summary = summary.rename(columns={"sample_id": "Sample", "source_A": "Source A", "target_B": "Target B",
                "source_cells": "Source cells", "target_cells": "Target cells", "valid_N": "Valid N",
                "mean_nearest_distance": "Mean", "median_nearest_distance": "Median"})
            table = summary.to_html(index=False, border=0, float_format=lambda number: f"{number:.3f}", na_rep="N/A")
            table = table.replace('<table class="dataframe">', '<table border="0" cellpadding="5" cellspacing="0" width="100%">')
            unit = escape(str(self.pair_results[0].parameters["coordinate_unit"]))
            self.nearest_summary.setText(f"<b>细胞类型 A 到最近 B 的平均距离（单位：{unit}）</b>" + table)
            self.nearest_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.table_model.set_frame(pd.concat([result.table for result in self.pair_results], ignore_index=True))
            self.overview.setText("<br>".join(escape(w) for result in self.pair_results for w in result.warnings))
            self.status.setText(f"完成：{len(value)} 种来源细胞分别到同一目标 B 的最近距离，未合并类型。")
            return
        result, distribution, spatial = value
        if distribution is None or spatial is None:
            return
        self._apply_result(result)
        self.distribution_plot.set_figure(distribution)
        self.spatial_plot.set_figure(spatial)
        self.status.setText(f"Nearest neighbor complete: {len(result.table):,} source cells.")
        summary = result.sample_summary.rename(columns={
            "sample_id": "Sample", "source_A": "Source A", "target_B": "Target B", "source_cells": "Source cells",
            "target_cells": "Target cells", "valid_N": "Valid N", "mean_nearest_distance": "Mean", "median_nearest_distance": "Median",
        })
        unit = escape(str(result.parameters["coordinate_unit"]))
        table = summary.to_html(index=False, border=0, float_format=lambda value: f"{value:.3f}", na_rep="N/A")
        table = table.replace('<table class="dataframe">',
                              '<table border="0" cellpadding="5" cellspacing="0" width="100%">')
        table = table.replace("<th>", '<th bgcolor="#edf1f5" align="left">').replace("<td>", '<td align="left">')
        text = f"<b>A → nearest B; mean/median in {unit}; complete unsampled distances</b>" + table
        self.nearest_summary.setText(text)
        self.overview.setText(text + "<br>" + "<br>".join(escape(w) for w in result.warnings) +
                              "<br>Proximity is descriptive, not proof of biological interaction.")
        self.results_tabs.setCurrentWidget(self.distribution_page)

    def _value_column(self) -> str:
        return "nearest_distance"

    def export_result(self) -> None:
        if getattr(self, "pair_results", ()):
            from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
            if input_token(self.dataset) != self._run_input_token:
                self._invalidate_multi_selection()
                return
        if len(getattr(self, "pair_results", ())) <= 1:
            super().export_result()
            return
        from spatial_protein_app.services.selection_exports import namespace_artifacts
        from spatial_protein_app.ui.selection_figures import nearest_selection_map_artifacts
        artifacts = nearest_selection_map_artifacts(self.pair_results)
        for index, result in enumerate(self.pair_results):
            artifacts.extend(namespace_artifacts(nearest_export_artifacts(result, build_nearest_neighbor_figures(result)),
                f"source_{index + 1:02d}", str(result.parameters["source_population"])))
        self.export_coordinator.open(artifacts, default_prefix=timestamped_stem("selected_samples", "nearest_neighbor"),
            default_folder=Path(self.dataset.source_path).parent / "exports")


class SpatialAnalysisRouter(QObject):
    """Legacy handle namespace, not a hidden QWidget that owns visible pages."""

    result_ready = Signal(str, object)

    def __init__(self, parent, panels):
        super().__init__(parent)
        self.dataset = None
        mapping = {"nearest_panel": "nearest_neighbor", "cell_density_panel": "cell_density",
            "colocalization_panel": "connections", "point_pattern_panel": "ripley",
            "interaction_network_panel": "interaction_network", "tumor_boundary_panel": "tumor_immune_boundary",
            "spatial_colocalization_panel": "spatial_colocalization"}
        self._panels = []
        for attribute, key in mapping.items():
            panel = panels[key]
            setattr(self, attribute, panel)
            self._panels.append(panel)
            name = {"connections": "colocalization", "ripley": "point_pattern",
                    "spatial_colocalization": "spatial_colocalization_index"}.get(key, key)
            panel.result_ready.connect(lambda result, key=name: self.result_ready.emit(key, result))
        self.spatial_colocalization_panel.protein_panel.result_ready.connect(
            lambda result: self.result_ready.emit("protein_protein_neighborhood_coenrichment", result))

    def set_dataset(self, dataset):
        self.dataset = dataset
        for panel in self._panels:
            panel.set_dataset(dataset)


class SpatialAnalysisPanel(QWidget):
    """Coordinate the user-facing spatial-neighborhood analysis pages."""

    result_ready = Signal(str, object)

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.dataset: SpatialDataset | None = None
        self.nearest_panel = NearestNeighborPanel(task_runner)
        self.cell_density_panel = CellDensityPanel(task_runner)
        self.colocalization_panel = ColocalizationPanel(task_runner, self)
        self.point_pattern_panel = PointPatternPanel(task_runner)
        self.interaction_network_panel = InteractionNetworkPanel(task_runner)
        self.tumor_boundary_panel = TumorImmuneBoundaryPanel(task_runner)
        self.spatial_colocalization_panel = SpatialColocalizationIndexPanel(task_runner)
        self.nearest_panel.result_ready.connect(lambda result: self._result_received("nearest_neighbor", result))
        self.cell_density_panel.result_ready.connect(lambda result: self._result_received("cell_density", result))
        self.colocalization_panel.result_ready.connect(lambda result: self._result_received("colocalization", result))
        self.point_pattern_panel.result_ready.connect(lambda result: self._result_received("point_pattern", result))
        self.interaction_network_panel.result_ready.connect(
            lambda result: self._result_received("interaction_network", result)
        )
        self.tumor_boundary_panel.result_ready.connect(
            lambda result: self._result_received("tumor_immune_boundary", result)
        )
        self.spatial_colocalization_panel.result_ready.connect(
            lambda result: self._result_received("spatial_colocalization_index", result)
        )
        self.spatial_colocalization_panel.protein_panel.result_ready.connect(
            lambda result: self._result_received("protein_protein_neighborhood_coenrichment", result)
        )
        self.analysis_tabs = QTabWidget(self)
        self.analysis_tabs.addTab(self.nearest_panel, "最近邻距离统计")
        self.analysis_tabs.addTab(self.cell_density_panel, "细胞密度热图")
        self.analysis_tabs.addTab(self.point_pattern_panel, "空间点模式分析")
        self.analysis_tabs.addTab(self.interaction_network_panel, "细胞相互作用网络")
        self.analysis_tabs.addTab(self.tumor_boundary_panel, "肿瘤-免疫边界分析")
        self.analysis_tabs.addTab(self.spatial_colocalization_panel, "空间共定位指数")
        layout = QVBoxLayout(self)
        layout.addWidget(self.analysis_tabs)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        self.dataset = dataset
        self.nearest_panel.set_dataset(dataset)
        self.cell_density_panel.set_dataset(dataset)
        self.colocalization_panel.set_dataset(dataset)
        self.point_pattern_panel.set_dataset(dataset)
        self.interaction_network_panel.set_dataset(dataset)
        self.tumor_boundary_panel.set_dataset(dataset)
        self.spatial_colocalization_panel.set_dataset(dataset)

    def _result_received(self, name: str, result: object) -> None:
        self.result_ready.emit(name, result)
