"""Independent protein mode hosted within Spatial Colocalization Index."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.protein_neighborhood_coenrichment import (
    ProteinNeighborhoodCoenrichmentConfig,
    protein_columns,
    run_protein_neighborhood_coenrichment,
)
from spatial_protein_app.analysis.protein_spatial_scores import compute_multi_protein_spatial_scores
from spatial_protein_app.services.export_artifact_providers import protein_coenrichment_export_artifacts
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.deferred_results import (
    clear_result_display,
    defer_parameter_redraw,
    reset_result_display,
    result_input_key,
    validate_result_input,
)
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.protein_coenrichment_plots import build_multi_protein_spatial_map, build_protein_coenrichment_heatmap


class ProteinCoenrichmentPanel(QWidget):
    """Use existing worker, responsive figure/pop-out, tables and artifact dialog."""

    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.card_native = card_native
        self.task_runner = task_runner
        self.dataset = None
        self.result = None
        self.task = None
        self._generation = 0
        root = QVBoxLayout(self)
        group = QGroupBox("Protein–Protein Neighborhood Co-enrichment parameters")
        self.parameters_box = group
        form = ParameterGrid(group, native=True) if card_native else QFormLayout(group)
        self.analysis_region = QComboBox()
        self.features = PopulationMultiSelect(selection_label="Protein features / 蛋白特征")
        self.radius = QDoubleSpinBox()
        self.grid_spacing = QDoubleSpinBox()
        for widget, value in ((self.radius, 50), (self.grid_spacing, 25)):
            widget.setDecimals(3)
            widget.setRange(.001, 1_000_000)
            widget.setValue(value)
            widget.setSuffix(" µm")
        form.addRow("Analysis region", self.analysis_region)
        form.addRow("Protein features", self.features)
        form.addRow("Neighborhood radius", self.radius)
        form.addRow("Grid spacing", self.grid_spacing)
        form.addRow("Neighborhood abundance", QLabel("Median"))
        if card_native:
            form.finish([("分析区域", self.analysis_region), ("蛋白特征", self.features),
                ("邻域半径", self.radius), ("网格步长", self.grid_spacing)])
        root.addWidget(group)
        actions = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.cancel_button = QPushButton("Cancel")
        self.export_button = QPushButton("Export...")
        self.progress = QProgressBar()
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("Import cells with CellMean_* features and ECM.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.results_tabs = ResultFlow()
        self.overview = QLabel("Run the analysis to view results.")
        self.overview.setWordWrap(True)
        self.overview.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        overview_page = QScrollArea()
        overview_page.setWidgetResizable(True)
        overview_page.setWidget(self.overview)
        self.heatmap = ResponsiveFigureWidget()
        spatial_page = QWidget()
        spatial_layout = QVBoxLayout(spatial_page)
        controls = QHBoxLayout()
        self.spatial_proteins = PopulationMultiSelect(selection_label="Proteins / 蛋白")
        controls.addWidget(QLabel("Selected proteins"))
        controls.addWidget(self.spatial_proteins, 1)
        controls.addWidget(QLabel("Enrichment percentile"))
        self.spatial_threshold = QDoubleSpinBox()
        self.spatial_threshold.setRange(50, 99)
        self.spatial_threshold.setDecimals(1)
        self.spatial_threshold.setValue(75)
        self.spatial_threshold.setSuffix(" %")
        controls.addWidget(self.spatial_threshold)
        self.update_spatial_button = QPushButton("Update spatial map")
        if card_native:
            self.update_spatial_button.hide()
        controls.addWidget(self.update_spatial_button)
        spatial_layout.addLayout(controls)
        self.spatial_summary = QLabel("Run protein analysis first.")
        self.spatial_summary.setWordWrap(True)
        spatial_layout.addWidget(self.spatial_summary)
        self.spatial_plot = ResponsiveFigureWidget()
        spatial_layout.addWidget(self.spatial_plot, 1)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        self.table_choice = QComboBox()
        self.table_choice.addItems(["Protein Pair Correlations", "Neighborhood Abundance", "Multi-Protein Spatial Scores"])
        self.table_model = DataFrameTableModel()
        self.table = QTableView()
        self.table.setModel(self.table_model)
        table_layout.addWidget(self.table_choice)
        table_layout.addWidget(self.table)
        self.results_tabs.addTab(overview_page, "Overview")
        self.results_tabs.addTab(self.heatmap, "Heatmap")
        self.results_tabs.addTab(spatial_page, "Spatial Map")
        self.results_tabs.addTab(table_page, "Table")
        root.addWidget(self.results_tabs, 1)
        self.export_coordinator = ExportCoordinator(task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(lambda busy: self.export_button.setEnabled(not busy and self.result is not None))
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.table_choice.currentIndexChanged.connect(self._update_table)
        self.update_spatial_button.clicked.connect(self.update_spatial_map)
        self._set_busy(False)

    def set_dataset(self, dataset) -> None:
        reset_result_display(self)
        if self.task is not None:
            self.task.cancel()
        self._generation += 1
        self.dataset = dataset
        self.result = None
        self.spatial_proteins.clear()
        self._clear_spatial_map()
        self.analysis_region.clear()
        if dataset.get_region("ecm") is not None:
            self.analysis_region.addItem("ECM", "ecm")
        else:
            self.analysis_region.addItem("ECM (missing)", None)
        if dataset.get_region("stroma") is not None:
            self.analysis_region.addItem("Stroma (explicit proxy)", "stroma")
        self.features.begin_update()
        self.features.clear()
        for column in protein_columns(dataset):
            item = QListWidgetItem(column.removeprefix("CellMean_"))
            item.setData(Qt.ItemDataRole.UserRole, column)
            item.setCheckState(Qt.CheckState.Unchecked if column.removeprefix("CellMean_").upper() == "DAPI" else Qt.CheckState.Checked)
            self.features.addItem(item)
        self.features.end_update()
        self.table_model.set_frame(pd.DataFrame())
        self.heatmap.canvas.figure.clear()
        self.heatmap.open_figure_button.set_figure_available(False)
        self.overview.setText("Run the analysis to view results.")
        self.status.setText(
            "Select at least two CellMean_* proteins."
            if self.features.count() else
            "No CellMean_* protein-expression columns were found. This analysis requires CellMean_* features."
        )
        self._set_busy(self.task is not None)

    def invalidate_parameters(self, *_args):
        if self.task is not None:
            self.task.cancel()
        self.task = self.result = None
        self._generation += 1
        if clear_result_display(self):
            for plot in (self.heatmap, self.spatial_plot):
                plot.canvas.figure.clear()
                plot.canvas.draw_idle()
                plot.open_figure_button.set_figure_available(False)
        self.table_model.set_frame(pd.DataFrame())
        self._set_busy(False)
        self.result_invalidated.emit()

    def run(self) -> None:
        if self.dataset is None or self.task is not None:
            return
        if self.analysis_region.currentData() is None:
            self.status.setText("Protein–Protein Neighborhood Co-enrichment requires an ECM region.")
            return
        if not self.features.count():
            self.status.setText("No CellMean_* protein-expression columns were found. This analysis requires CellMean_* features.")
            return
        columns = tuple(self.features.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.features.count())
                        if self.features.item(i).checkState() == Qt.CheckState.Checked)
        if len(columns) < 2:
            self.status.setText("Please select at least two protein features.")
            return
        self._pending_spatial_proteins = tuple(self.spatial_proteins.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.spatial_proteins.count())
            if self.spatial_proteins.item(i).checkState() == Qt.CheckState.Checked)
        if not self.spatial_proteins.count():
            self._pending_spatial_proteins = columns
        elif self.card_native and tuple(getattr(self, "_completed_protein_columns", ())) != columns:
            # Changing the primary feature list may replace the available
            # spatial subset. Keep deliberate subsets when they remain valid.
            self._pending_spatial_proteins = columns
        if self.card_native and len(self._pending_spatial_proteins) < 2:
            self.status.setText("Please select at least two proteins for the spatial map, then confirm.")
            return
        config = ProteinNeighborhoodCoenrichmentConfig(
            columns, self.radius.value(), self.grid_spacing.value(), str(self.analysis_region.currentData()),
        )
        dataset, generation = self.dataset, self._generation
        frozen_input = result_input_key(self)
        proteins = self._pending_spatial_proteins
        threshold = self.spatial_threshold.value() / 100
        region = dataset.get_region(config.analysis_region_role)
        geometry = region.geometry if region is not None else None

        def work(cancel, progress):
            result = run_protein_neighborhood_coenrichment(dataset, config, cancel_event=cancel, progress=progress)
            if self.card_native:
                # Prepare both views atomically from the same frozen draft. An
                # error leaves all previously accepted artists untouched.
                result.spatial_score = compute_multi_protein_spatial_scores(result, proteins, threshold)
                return (generation, result, build_protein_coenrichment_heatmap(result),
                    build_multi_protein_spatial_map(result.spatial_score, clip_geometry=geometry))
            return generation, result, build_protein_coenrichment_heatmap(result)

        self._set_busy(True)
        self.progress.setValue(0)
        pool = getattr(self.task_runner, "pool", None)
        task = CancellableTask(work) if pool is not None else self.task_runner.submit(work)
        self.task = task
        def current():
            return generation == self._generation and self.task is task and not getattr(self, "_ui_disposed", False)
        task.signals.result.connect(lambda payload: self._complete(payload)
            if current() and validate_result_input(self, frozen_input) else None)
        task.signals.error.connect(lambda message, trace: self._error(message, trace) if current() else None)
        task.signals.progress.connect(lambda value, message: self._progress(value, message) if current() else None)
        task.signals.cancelled.connect(lambda: self.status.setText("Cancelled; no partial result stored.") if current() else None)
        task.signals.finished.connect(lambda: self._finished() if current() else None)
        if pool is not None:
            pool.start(task)

    def _complete(self, payload) -> None:
        generation, result, figure = payload[:3]
        if generation != self._generation:
            return
        self.result = result
        self.heatmap.set_figure(figure)
        self._update_table()
        p = result.parameters
        self.overview.setText("\n".join([
            f"Analysis region: {p['analysis_region_role']} — {p['analysis_region_source']}",
            f"Region interpretation: {p.get('region_interpretation', 'user-supplied annotation')}",
            f"Neighborhood mode: Grid-centered; Radius: {p['radius_um']:g} µm; Grid spacing: {p['grid_spacing_um']:g} µm",
            "Aggregation: Median; Correlation: Spearman (not pixel-level colocalization)",
            "Selected proteins: " + ", ".join(c.removeprefix("CellMean_") for c in p["selected_protein_columns"]),
            f"Total grid centers: {p['n_total_grid_centers']}; Valid neighborhoods: {p['n_valid_neighborhoods']}",
            f"Empty neighborhoods excluded: {p['n_empty_neighborhoods']}; Cells inside region: {p['n_cells_in_region']}",
            *result.warnings,
        ]))
        self.status.setText(f"Protein co-enrichment complete: {p['n_valid_neighborhoods']} valid neighborhoods.")
        self._applying_result = True
        try:
            self.spatial_proteins.begin_update()
            self.spatial_proteins.clear()
            for column in p["selected_protein_columns"]:
                item = QListWidgetItem(column.removeprefix("CellMean_"))
                item.setData(Qt.ItemDataRole.UserRole, column)
                requested = getattr(self, "_pending_spatial_proteins", p["selected_protein_columns"])
                item.setCheckState(Qt.CheckState.Checked if column in requested else Qt.CheckState.Unchecked)
                self.spatial_proteins.addItem(item)
            self.spatial_proteins.end_update()
            self._completed_protein_columns = tuple(p["selected_protein_columns"])
            if len(payload) == 4:
                self.spatial_plot.set_figure(payload[3])
                self._spatial_summary(result.spatial_score)
                self._update_table()
            else:
                self.update_spatial_map()
        finally:
            self._applying_result = False
        self.results_tabs.setCurrentIndex(0)
        self.result_ready.emit(result)

    def _update_table(self, _index: int = 0) -> None:
        if self.result is not None:
            choice = self.table_choice.currentIndex()
            if choice == 2:
                table = self.result.spatial_score.score_table if self.result.spatial_score is not None else pd.DataFrame()
            else:
                table = self.result.pair_statistics_table if choice == 0 else self.result.neighborhood_abundance_table
            self.table_model.set_frame(table)

    def _clear_spatial_map(self) -> None:
        if self.result is not None:
            self.result.spatial_score = None
        self.spatial_plot.canvas.figure.clear()
        self.spatial_plot.canvas.draw_idle()
        self.spatial_plot.open_figure_button.set_figure_available(False)
        self.spatial_summary.setText("No spatial score result. Select at least two proteins and update.")

    def update_spatial_map(self) -> None:
        if defer_parameter_redraw(self):
            return
        if self.result is None:
            return
        proteins = tuple(self.spatial_proteins.item(i).data(Qt.ItemDataRole.UserRole)
                         for i in range(self.spatial_proteins.count())
                         if self.spatial_proteins.item(i).checkState() == Qt.CheckState.Checked)
        try:
            # UI percent -> fraction conversion happens only here. No neighborhood work.
            score = compute_multi_protein_spatial_scores(self.result, proteins, self.spatial_threshold.value() / 100)
            region = self.dataset.get_region(self.result.parameters["analysis_region_role"]) if self.dataset else None
            figure = build_multi_protein_spatial_map(score, clip_geometry=region.geometry if region else None)
        except ValueError as error:
            self._clear_spatial_map()
            self.spatial_summary.setText(str(error))
            self._update_table()
            return
        self.result.spatial_score = score
        self.spatial_plot.set_figure(figure)
        self._spatial_summary(score)
        self._update_table()

    def _spatial_summary(self, score) -> None:
        p = score.parameters
        self.spatial_summary.setText(
            "Selected proteins: " + ", ".join(c.removeprefix("CellMean_") for c in p["spatial_map_selected_proteins"])
            + f"; Threshold: {100 * p['percentile_threshold']:g}th percentile\n"
            + f"Valid: {p['valid_score_neighborhood_count']}; Invalid: {p['invalid_score_neighborhood_count']}; "
            + f"Fully co-enriched: {p['fully_coenriched_neighborhood_count']}/{p['valid_score_neighborhood_count']} "
            + f"({100 * p['fully_coenriched_fraction']:.1f}%); Mean score: {p['mean_coenrichment_score']:.3f}"
            + ("\n" + "\n".join(score.warnings) if score.warnings else "")
        )

    def _error(self, message, traceback) -> None:
        logging.getLogger(__name__).error("Protein co-enrichment failed: %s\n%s", message, traceback)
        self.status.setText(f"Analysis failed: {message}")

    def _progress(self, value, message) -> None:
        self.progress.setValue(value)
        self.status.setText(message)

    def _finished(self) -> None:
        self.task = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and self.dataset is not None)
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self.result is not None)
        self.update_spatial_button.setEnabled(not busy and self.result is not None)

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()

    def export_results(self) -> None:
        if self.result is None or self.dataset is None:
            return
        if not validate_result_input(self):
            return
        self.export_coordinator.open(
            protein_coenrichment_export_artifacts(self.result, self.heatmap.canvas.figure,
                                                 self.spatial_plot.canvas.figure
                                                 if self.result.spatial_score is not None else None),
            default_prefix="protein_coenrichment", default_folder=Path(self.dataset.source_path).parent / "exports",
        )
