"""PySide6 page for Tumor-Immune Boundary Analysis."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event

import pandas as pd
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.populations import population_values
from spatial_protein_app.analysis.region_domain import observation_domain
from spatial_protein_app.analysis.tumor_immune_boundary import (
    TumorImmuneBoundaryConfig,
    run_tumor_immune_boundary,
    validate_distance_band_edges,
)
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.tumor_boundary_results import TumorImmuneBoundaryResult
from spatial_protein_app.services.boundary_tables import COUNTS_TABLE_TITLE, immune_cell_counts_by_band
from spatial_protein_app.services.export_artifact_providers import tumor_boundary_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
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
from spatial_protein_app.ui.widgets.population_multiselect import CellTypeSingleSelect, PopulationMultiSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import populate_phenotype_sources, populate_population_list, selected_populations
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.tumor_boundary_plots import (
    build_ecm_distance_histogram,
    build_tumor_boundary_quantification,
    build_tumor_boundary_spatial_map,
)

LOGGER = logging.getLogger("spatial_protein_app.ui.tumor_boundary")
PREFERRED_IMMUNE_POPULATIONS = ("CD8 T", "CD4 T", "Treg", "Macrophage")


class TumorImmuneBoundaryPanel(QWidget):
    """Run tissue-clipped tumor/ECM infiltration analysis in the worker pool."""

    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.card_native = card_native
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: TumorImmuneBoundaryResult | None = None
        self.task: CancellableTask | None = None
        self._dataset_generation = 0
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        parameters = QGroupBox("Tumor-Immune Boundary parameters")
        form = ParameterGrid(parameters, native=True) if self.card_native else QFormLayout(parameters)
        self.sample = QComboBox()
        self.tumor_region = QComboBox()
        self.ecm_region = QComboBox()
        self.tissue_region = QComboBox()
        self.phenotype_source = QComboBox()
        self.populations = PopulationMultiSelect()
        self.populations.setMaximumHeight(130)
        self.band_edges = QLineEdit("0, 50, 100, 200, 300")
        form.addRow("Sample", self.sample)
        form.addRow("Tumor region", self.tumor_region)
        form.addRow("ECM region", self.ecm_region)
        form.addRow("Tissue region", self.tissue_region)
        form.addRow("Population source", self.phenotype_source)
        form.addRow("Immune populations", self.populations)
        form.addRow("Distance bands (µm)", self.band_edges)
        if self.card_native:
            form.finish([("样本", self.sample), ("肿瘤区域", self.tumor_region), ("ECM 区域", self.ecm_region),
                ("组织区域", self.tissue_region), ("CellType 字段", self.phenotype_source),
                ("免疫细胞类型", self.populations), ("距离分带（µm）", self.band_edges)])
        root.addWidget(parameters)

        actions = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.cancel_button = QPushButton("Cancel")
        self.export_button = QPushButton("Export...")
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.progress = QProgressBar()
        actions.addWidget(self.run_button)
        actions.addWidget(self.cancel_button)
        actions.addWidget(self.export_button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("Import cells and Tumor; ECM and Tissue are optional.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.export_coordinator = ExportCoordinator(self.task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(
            lambda busy: self.export_button.setEnabled(not busy and self.result is not None)
        )
        self.results_tabs = ResultFlow()
        self.overview = QLabel("Run the analysis to view results.")
        self.overview.setWordWrap(True)
        overview_page = QWidget()
        overview_layout = QVBoxLayout(overview_page)
        overview_layout.addWidget(self.overview)
        overview_layout.addStretch(1)
        self.spatial_plot = ResponsiveFigureWidget()
        self.quantification_plot = ResponsiveFigureWidget()
        histogram_page = QWidget()
        histogram_layout = QVBoxLayout(histogram_page)
        histogram_controls = QHBoxLayout()
        histogram_controls.addWidget(QLabel("Immune subtype"))
        self.histogram_population = CellTypeSingleSelect()
        histogram_controls.addWidget(self.histogram_population)
        self.log_ecm_distance_axis = QCheckBox("Log X axis / 横轴取 log")
        histogram_controls.addWidget(self.log_ecm_distance_axis)
        histogram_controls.addStretch(1)
        histogram_layout.addLayout(histogram_controls)
        self.histogram_plot = ResponsiveFigureWidget()
        histogram_layout.addWidget(self.histogram_plot, 1)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        self.table_model = DataFrameTableModel()
        self.statistics_table = QTableView()
        self.statistics_table.setModel(self.table_model)
        self.statistics_table.setAlternatingRowColors(True)
        table_layout.addWidget(self.statistics_table)
        self.results_tabs.addTab(overview_page, "Summary")
        self.results_tabs.addTab(self.spatial_plot, "Spatial Map")
        self.results_tabs.addTab(self.quantification_plot, "Quantification")
        self.results_tabs.addTab(histogram_page, "ECM Distance Histogram")
        self.results_tabs.addTab(table_page, "Statistics Table")
        self.immune_counts_page = QWidget()
        self.immune_counts_page.setProperty("showRequiredResultTable", True)
        counts_layout = QVBoxLayout(self.immune_counts_page)
        counts_layout.addWidget(QLabel(COUNTS_TABLE_TITLE))
        self.immune_counts_model = DataFrameTableModel()
        self.immune_counts_table = QTableView()
        self.immune_counts_table.setModel(self.immune_counts_model)
        self.immune_counts_table.setAlternatingRowColors(True)
        self.immune_counts_table.setMinimumHeight(260)
        counts_layout.addWidget(self.immune_counts_table)
        self.results_tabs.addTab(self.immune_counts_page, COUNTS_TABLE_TITLE)
        root.addWidget(self.results_tabs, 1)

        self.phenotype_source.currentIndexChanged.connect(self._refresh_populations)
        self.sample.currentIndexChanged.connect(self._refresh_populations)
        self.histogram_population.currentIndexChanged.connect(self._refresh_histogram)
        self.log_ecm_distance_axis.toggled.connect(self._refresh_histogram)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.results_tabs.currentChanged.connect(self._refresh_visible_plot)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        """Populate concise controls from cells and required region annotations."""

        reset_result_display(self)

        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._dataset_generation += 1
        self.dataset = dataset
        self.result = None
        for widget in (self.spatial_plot, self.quantification_plot, self.histogram_plot):
            widget.canvas.figure.clear()
            widget.toolbar.update()
            widget.canvas.draw_idle()
            widget.open_figure_button.set_figure_available(False)
        self.overview.setText("Run the analysis to view results.")
        self.progress.setValue(0)
        self.cancel_button.setEnabled(False)
        self.sample.clear()
        for sample in dataset.sample_values():
            self.sample.addItem(sample, sample)
        self._set_region_combo(self.tumor_region, dataset, "tumor", "Tumor")
        self._set_region_combo(self.ecm_region, dataset, "ecm", "ECM")
        self._set_region_combo(self.tissue_region, dataset, "tissue", "Tissue")
        populate_phenotype_sources(self.phenotype_source, dataset)
        cell_type_index = next(
            (
                index
                for index in range(self.phenotype_source.count())
                if str(self.phenotype_source.itemData(index)).casefold() == "celltype"
            ),
            -1,
        )
        if cell_type_index >= 0:
            self.phenotype_source.setCurrentIndex(cell_type_index)
        self._refresh_populations()
        self.histogram_population.clear()
        self.table_model.set_frame(pd.DataFrame())
        self.immune_counts_model.set_frame(pd.DataFrame())
        self.export_button.setEnabled(False)
        ready = self._regions_ready()
        self.run_button.setEnabled(ready)
        self.status.setText(
            "Select immune populations and outward distance bands. ECM and Tissue are optional."
            if ready
            else "Tumor region is required for Tumor-Immune Boundary Analysis."
        )

    @staticmethod
    def _set_region_combo(widget: QComboBox, dataset: SpatialDataset, role: str, label: str) -> None:
        widget.clear()
        annotation = dataset.get_region(role)
        missing = "required" if role == "tumor" else "not provided; optional"
        widget.addItem(label if annotation is not None else f"{label} ({missing})", role if annotation else None)

    def _regions_ready(self) -> bool:
        return self.dataset is not None and self.dataset.get_region("tumor") is not None

    def _refresh_populations(self) -> None:
        if self.dataset is None or self.phenotype_source.currentData() is None:
            self.populations.clear()
            return
        column = str(self.phenotype_source.currentData())
        if column not in self.dataset.frame.columns:
            self.populations.clear()
            return
        from dataclasses import replace
        frame = self.dataset.frame
        sample_column = self.dataset.field_mapping.get("sample_id")
        if sample_column:
            frame = frame.loc[frame[sample_column].astype(str).eq(str(self.sample.currentData()))]
        subset = replace(self.dataset, frame=frame)
        values = population_values(frame, column)
        preferred_lookup = {name.casefold() for name in PREFERRED_IMMUNE_POPULATIONS}
        preferred = {value for value in values if str(value).casefold() in preferred_lookup}
        populate_population_list(self.populations, subset, column, checked_values=preferred)

    def invalidate_parameters(self, *_args) -> None:
        if self.task is not None:
            self.task.cancel()
        self.task = self.result = None
        self._dataset_generation += 1
        if clear_result_display(self):
            for plot in (self.spatial_plot, self.quantification_plot, self.histogram_plot):
                plot.canvas.figure.clear()
                plot.canvas.draw_idle()
                plot.open_figure_button.set_figure_available(False)
        self.table_model.set_frame(pd.DataFrame())
        self._set_busy(False)
        self.result_invalidated.emit()

    def run(self) -> None:
        """Validate inputs and submit backend plus scientific plot construction."""

        if self.dataset is None:
            return
        try:
            edges = validate_distance_band_edges([float(value.strip()) for value in self.band_edges.text().split(",")])
        except ValueError as error:
            self.status.setText(str(error))
            return
        population_column = str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() else ""
        populations = selected_populations(self.populations, population_column)
        if not populations:
            self.status.setText("Select at least one immune population.")
            return
        config = TumorImmuneBoundaryConfig(
            population_column=population_column,
            selected_populations=tuple(population.value for population in populations),
            distance_band_edges_um=edges,
            sample_id=str(self.sample.currentData()),
        )
        dataset = self.dataset
        generation = self._dataset_generation
        self._pending_histogram_population = self.histogram_population.currentData()
        frozen_input = result_input_key(self)

        def work(cancel: Event, progress: Callable[[int, str], None]) -> object:
            result = run_tumor_immune_boundary(dataset, config, cancel_event=cancel, progress=progress)
            if cancel.is_set():
                return generation, None, None
            figures = self._build_figures(result, dataset)
            return generation, result, figures

        self._set_busy(True)
        self.progress.setValue(0)
        task = self.task_runner.submit(work)
        self.task = task

        def is_current() -> bool:
            return generation == self._dataset_generation and self.task is task

        task.signals.result.connect(lambda value: self._task_complete(value)
            if is_current() and validate_result_input(self, frozen_input) else None)
        task.signals.error.connect(lambda message, traceback: self._task_error(message, traceback) if is_current() else None)
        task.signals.cancelled.connect(
            lambda: self.status.setText("Cancelled; no partial result was stored.") if is_current() else None
        )
        task.signals.progress.connect(lambda value, message: self._task_progress(value, message) if is_current() else None)
        task.signals.finished.connect(lambda: self._task_finished() if is_current() else None)

    @staticmethod
    def _build_figures(result: TumorImmuneBoundaryResult, dataset: SpatialDataset) -> dict[str, Figure]:
        tumor = dataset.get_region("tumor")
        ecm = dataset.get_region("ecm")
        tissue, _ = observation_domain(dataset)
        if tumor is None:
            raise ValueError("Tumor region is required for plotting.")
        population = str(result.parameters["selected_populations"][0])
        figures = {
            "spatial_map": build_tumor_boundary_spatial_map(result, tumor.geometry, ecm.geometry if ecm else None, tissue),
            "quantification": build_tumor_boundary_quantification(result),
        }
        if result.parameters.get("ecm_available", True):
            figures["ecm_distance_histogram"] = build_ecm_distance_histogram(result, population)
        return figures

    def _task_complete(self, value: object) -> None:
        generation, result, figures = value
        if generation != self._dataset_generation or result is None:
            return
        self.result = result
        self.table_model.set_frame(result.statistics)
        self.immune_counts_model.set_frame(immune_cell_counts_by_band(result))
        self.immune_counts_table.resizeColumnsToContents()
        self.spatial_plot.set_figure(figures["spatial_map"])
        self.quantification_plot.set_figure(figures["quantification"])
        has_ecm = "ecm_distance_histogram" in figures
        self.results_tabs.setTabVisible(3, has_ecm)
        if has_ecm:
            self.histogram_plot.set_figure(figures["ecm_distance_histogram"])
        self.histogram_population.blockSignals(True)
        self.histogram_population.clear()
        for population in result.parameters["selected_populations"]:
            self.histogram_population.addItem(str(population), str(population))
        requested = self.histogram_population.findData(getattr(self, "_pending_histogram_population", None))
        if requested >= 0:
            self.histogram_population.setCurrentIndex(requested)
        self.histogram_population.blockSignals(False)
        self._refresh_histogram()
        self.overview.setText(self._summary_html(result))
        self.results_tabs.setCurrentIndex(0)
        self.export_button.setEnabled(True)
        valid = int(result.parameters["valid_distance_bands"])
        total = int(result.parameters["configured_distance_bands"])
        self.status.setText(f"Tumor-Immune Boundary Analysis complete: {valid}/{total} valid distance bands.")
        self.result_ready.emit(result)

    @staticmethod
    def _summary_html(result: TumorImmuneBoundaryResult) -> str:
        edges = result.parameters["distance_band_edges_um"]
        populations = ", ".join(result.parameters["selected_populations"])
        valid = int(result.parameters["valid_distance_bands"])
        total = int(result.parameters["configured_distance_bands"])
        lines = [
            f"<b>Tumor region:</b> {result.parameters['tumor_region_source']}",
            f"<b>ECM region:</b> {result.parameters['ecm_region_source']}",
            f"<b>Tissue region:</b> {result.parameters['tissue_region_source']}",
            f"<b>Area domain:</b> {result.parameters['domain_source']}",
            f"<b>Distance range:</b> {float(edges[0]):g}–{float(edges[-1]):g} µm",
            f"<b>Valid distance bands:</b> {valid} / {total}",
            f"<b>Selected immune populations:</b> {populations}",
        ]
        if valid == total:
            lines.append("<b>All configured distance bands contain positive analysis area.</b>")
        for _, row in result.statistics.iterrows():
            if "ECM (%)" in row:
                lines.append(f"<b>{row['Distance band']} ECM:</b> {float(row['ECM (%)']):.2f}%")
        lines.extend(result.warnings)
        for row in result.summary.itertuples(index=False):
            if row.Measure == "Total selected subtype cells":
                lines.append(f"<b>{row.Population} total:</b> {int(row.Value):,} cells")
            elif row.Measure == "Observed infiltration extent":
                extent = "Not observed" if pd.isna(row.Value) else f"{float(row.Value):g} µm"
                lines.append(f"<b>{row.Population} observed infiltration extent:</b> {extent}")
        return "<br>".join(lines)

    def _refresh_histogram(self, _index: int = -1) -> None:
        if defer_parameter_redraw(self):
            return
        if self.result is None or not self.result.parameters.get("ecm_available", True) or self.histogram_population.currentData() is None:
            return
        self.histogram_plot.set_figure(
            build_ecm_distance_histogram(
                self.result,
                str(self.histogram_population.currentData()),
                log_x=self.log_ecm_distance_axis.isChecked(),
            )
        )
        self.result.parameters["ecm_distance_display_xscale"] = (
            "log" if self.log_ecm_distance_axis.isChecked() else "linear"
        )
        self.result.parameters["ecm_distance_display_population"] = str(self.histogram_population.currentData())
        self.result.parameters["log_display_nonpositive_policy"] = (
            "omit from plot and annotate count; raw values retained"
        )

    def _task_error(self, message: str, traceback: str) -> None:
        LOGGER.error("Tumor-boundary analysis failed: %s\n%s", message, traceback)
        self.status.setText(f"Tumor-Immune Boundary Analysis failed: {message}")

    def _task_progress(self, value: int, message: str) -> None:
        self.progress.setValue(value)
        self.status.setText(message)

    def _task_finished(self) -> None:
        self._set_busy(False)
        self.task = None

    def _set_busy(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and self._regions_ready())
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self.result is not None)

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; the current geometry operation will finish safely.")

    def export_results(self) -> None:
        """Open the shared selective artifact dialog."""

        if self.result is None or self.dataset is None:
            return
        if not validate_result_input(self):
            return
        figures = self._build_figures(self.result, self.dataset)
        population = str(self.histogram_population.currentData() or self.result.parameters["selected_populations"][0])
        if self.result.parameters.get("ecm_available", True):
            figures["ecm_distance_histogram"] = build_ecm_distance_histogram(
                self.result,
                population,
                log_x=self.log_ecm_distance_axis.isChecked(),
            )
        artifacts = tumor_boundary_export_artifacts(self.result, figures)
        self.export_coordinator.open(
            artifacts,
            default_prefix=timestamped_stem(str(self.result.parameters["sample"]), "tumor_immune_boundary"),
            default_folder=Path(self.dataset.source_path).parent / "exports",
        )

    def _refresh_visible_plot(self, _index: int) -> None:
        for widget in (self.spatial_plot, self.quantification_plot, self.histogram_plot):
            if widget.isVisible():
                widget.schedule_refresh()
