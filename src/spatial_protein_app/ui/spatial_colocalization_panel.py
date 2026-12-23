"""PySide6 page for ECM cell-level Spatial Colocalization Index."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event

import pandas as pd
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.populations import population_values
from spatial_protein_app.analysis.region_domain import enrichment_region
from spatial_protein_app.analysis.spatial_colocalization import (
    SpatialColocalizationIndexConfig,
    run_spatial_colocalization_index,
)
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.spatial_colocalization_results import SpatialColocalizationIndexResult
from spatial_protein_app.services.export_artifact_providers import spatial_colocalization_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.deferred_results import (
    ResultModeFlow,
    clear_result_display,
    reset_result_display,
    result_input_key,
    validate_result_input,
)
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.protein_coenrichment_panel import ProteinCoenrichmentPanel
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import populate_phenotype_sources, populate_population_list, selected_populations
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.spatial_colocalization_plots import (
    build_enrichment_heatmap,
    build_neighborhood_voronoi_map,
)

LOGGER = logging.getLogger("spatial_protein_app.ui.spatial_colocalization")
PREFERRED_POPULATIONS = ("CD8 T", "CD4 T", "Treg", "Macrophage")


class SpatialColocalizationIndexPanel(QWidget):
    """Run fixed-radius neighborhood enrichment inside a selected ECM/Stroma region."""

    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False) -> None:
        super().__init__(parent)
        self.card_native = card_native
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: SpatialColocalizationIndexResult | None = None
        self.task: CancellableTask | None = None
        self._dataset_generation = 0
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        self.analysis_mode = QComboBox()
        self.analysis_mode.addItem("Cell–Cell Neighborhood Enrichment", "cell")
        self.analysis_mode.addItem("Protein–Protein Neighborhood Co-enrichment", "protein")
        mode_row = QFormLayout()
        mode_row.addRow("Analysis mode", self.analysis_mode)
        outer.addLayout(mode_row)
        self.mode_pages = ResultModeFlow(self) if self.card_native else QStackedWidget()
        self.cell_page = QWidget()
        self.mode_pages.addWidget(self.cell_page)
        self.protein_panel = ProteinCoenrichmentPanel(self.task_runner, self.mode_pages, card_native=self.card_native)
        self.mode_pages.addWidget(self.protein_panel)
        outer.addWidget(self.mode_pages, 1)
        self.analysis_mode.currentIndexChanged.connect(self.mode_pages.setCurrentIndex)
        root = QVBoxLayout(self.cell_page)
        root.setContentsMargins(0, 0, 0, 0)
        group = QGroupBox("Spatial Colocalization Index parameters")
        self.cell_parameters = group
        form = ParameterGrid(group, native=True) if self.card_native else QFormLayout(group)
        self.analysis_region = QComboBox()
        self.phenotype_source = QComboBox()
        self.populations = PopulationMultiSelect()
        self.populations.setMaximumHeight(130)
        self.radius = QDoubleSpinBox()
        self.radius.setRange(0.001, 1_000_000.0)
        self.radius.setDecimals(3)
        self.radius.setValue(50.0)
        self.radius.setSuffix(" µm")
        form.addRow("Analysis region", self.analysis_region)
        self.expansion = QDoubleSpinBox()
        self.expansion.setRange(0.001, 1_000_000)
        self.expansion.setDecimals(3)
        self.expansion.setValue(300)
        self.expansion.setSuffix(" µm")
        self.expansion_label = QLabel("Tumor outward distance")
        form.addRow(self.expansion_label, self.expansion)
        self.expansion.hide()
        self.expansion_label.hide()
        form.addRow("Population source", self.phenotype_source)
        form.addRow("Cell populations", self.populations)
        form.addRow("Neighborhood radius", self.radius)
        if self.card_native:
            form.finish([("分析区域", self.analysis_region), ("CellType 字段", self.phenotype_source),
                ("细胞类型", self.populations), ("邻域半径", self.radius), (self.expansion_label, self.expansion)])
        root.addWidget(group)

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
        self.status = QLabel("Import cells and ECM, Stroma, or Tumor regions to enable this analysis.")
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
        summary_page = QWidget()
        summary_layout = QVBoxLayout(summary_page)
        summary_layout.addWidget(self.overview)
        summary_layout.addStretch(1)
        self.neighborhood_map = ResponsiveFigureWidget()
        self.enrichment_heatmap = ResponsiveFigureWidget()
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        self.table_model = DataFrameTableModel()
        self.statistics_table = QTableView()
        self.statistics_table.setModel(self.table_model)
        self.statistics_table.setAlternatingRowColors(True)
        table_layout.addWidget(self.statistics_table)
        self.results_tabs.addTab(summary_page, "Summary")
        self.results_tabs.addTab(self.neighborhood_map, "Neighborhood Map")
        self.results_tabs.addTab(self.enrichment_heatmap, "Enrichment Heatmap")
        self.results_tabs.addTab(table_page, "Statistics Table")
        root.addWidget(self.results_tabs, 1)

        self.phenotype_source.currentIndexChanged.connect(self._refresh_populations)
        self.analysis_region.currentIndexChanged.connect(self._region_changed)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.results_tabs.currentChanged.connect(self._refresh_visible_plot)
        if self.card_native:
            self.mode_pages.configure([self.cell_parameters, self.protein_panel.parameters_box],
                                      [self.results_tabs, self.protein_panel.results_tabs])
            self.result_ready.connect(lambda _result: self.mode_pages.accepted(0))
            self.protein_panel.result_ready.connect(lambda _result: self.mode_pages.accepted(1))
            self.analysis_mode.currentIndexChanged.connect(self._draft_mode_changed)

    def _draft_mode_changed(self, _index):
        self.invalidate_parameters()
        self.protein_panel.invalidate_parameters()

    def set_dataset(self, dataset: SpatialDataset) -> None:
        """Populate region and CellType controls from the current dataset."""

        reset_result_display(self)
        if self.card_native:
            self.mode_pages.reset()

        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._dataset_generation += 1
        self.dataset = dataset
        self.protein_panel.set_dataset(dataset)
        self.result = None
        for widget in (self.neighborhood_map, self.enrichment_heatmap):
            widget.canvas.figure.clear()
            widget.toolbar.update()
            widget.canvas.draw_idle()
            widget.open_figure_button.set_figure_available(False)
        self.overview.setText("Run the analysis to view results.")
        self.progress.setValue(0)
        self.cancel_button.setEnabled(False)
        self.analysis_region.clear()
        if dataset.get_region("ecm") is not None:
            self.analysis_region.addItem("ECM", "ecm")
        if dataset.get_region("stroma") is not None:
            self.analysis_region.addItem("Annotated Stroma", "stroma")
        if dataset.get_region("tumor") is not None:
            self.analysis_region.addItem("Tumor outward region (not measured ECM)", "tumor_buffer")
        if self.analysis_region.count() == 0:
            self.analysis_region.addItem("ECM / Stroma / Tumor region missing", None)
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
        self.table_model.set_frame(pd.DataFrame())
        self.export_button.setEnabled(False)
        self.run_button.setEnabled(self.analysis_region.currentData() is not None)
        self.status.setText(
            "Select cell populations and run fixed-radius enrichment."
            if self.analysis_region.currentData() is not None
            else "Import ECM, annotated Stroma, or Tumor to define the analysis region."
        )

    def _region_changed(self, _index: int = -1) -> None:
        is_buffer = self.analysis_region.currentData() == "tumor_buffer"
        self.expansion.setVisible(is_buffer)
        self.expansion_label.setVisible(is_buffer)
        self.run_button.setEnabled(self.task is None and self.dataset is not None and self.analysis_region.currentData() is not None)

    def _refresh_populations(self) -> None:
        if self.dataset is None or self.phenotype_source.currentData() is None:
            self.populations.clear()
            return
        column = str(self.phenotype_source.currentData())
        values = population_values(self.dataset.frame, column)
        preferred_names = {name.casefold() for name in PREFERRED_POPULATIONS}
        preferred = {value for value in values if str(value).casefold() in preferred_names}
        populate_population_list(self.populations, self.dataset, column, checked_values=preferred)

    def invalidate_parameters(self, *_args):
        if self.task is not None:
            self.task.cancel()
        self.task = self.result = None
        self._dataset_generation += 1
        if clear_result_display(self):
            for plot in (self.neighborhood_map, self.enrichment_heatmap):
                plot.canvas.figure.clear()
                plot.canvas.draw_idle()
                plot.open_figure_button.set_figure_available(False)
        self.table_model.set_frame(pd.DataFrame())
        self._set_busy(False)
        self.result_invalidated.emit()

    def run(self) -> None:
        """Submit region filtering, shared-neighborhood aggregation, and figures."""

        if self.dataset is None or self.analysis_region.currentData() is None:
            return
        population_column = str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() else ""
        populations = selected_populations(self.populations, population_column)
        if not populations:
            self.status.setText("Select at least one cell population.")
            return
        config = SpatialColocalizationIndexConfig(
            population_column=population_column,
            selected_populations=tuple(population.value for population in populations),
            radius_um=self.radius.value(),
            analysis_region_role=str(self.analysis_region.currentData()),
            tumor_expansion_um=self.expansion.value(),
        )
        dataset = self.dataset
        generation = self._dataset_generation
        frozen_input = result_input_key(self)

        def work(cancel: Event, progress: Callable[[int, str], None]) -> object:
            result = run_spatial_colocalization_index(dataset, config, cancel_event=cancel, progress=progress)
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
    def _build_figures(result: SpatialColocalizationIndexResult, dataset: SpatialDataset) -> dict[str, Figure]:
        region, _, _ = enrichment_region(
            dataset, str(result.parameters["analysis_region_role"]), float(result.parameters.get("tumor_expansion_um", 300.0)),
        )
        tumor = dataset.get_region("tumor")
        return {
            "neighborhood_map": build_neighborhood_voronoi_map(
                result,
                region,
                tumor.geometry if tumor is not None else None,
            ),
            "enrichment_heatmap": build_enrichment_heatmap(result),
        }

    def _task_complete(self, value: object) -> None:
        generation, result, figures = value
        if generation != self._dataset_generation or result is None:
            return
        self.result = result
        self.table_model.set_frame(result.pair_statistics)
        self.neighborhood_map.set_figure(figures["neighborhood_map"])
        self.enrichment_heatmap.set_figure(figures["enrichment_heatmap"])
        self.overview.setText(self._summary_html(result))
        self.results_tabs.setCurrentIndex(0)
        self.export_button.setEnabled(True)
        self.status.setText(
            f"Spatial Colocalization Index complete: {int(result.parameters['total_region_cells']):,} region cells."
        )
        self.result_ready.emit(result)

    @staticmethod
    def _summary_html(result: SpatialColocalizationIndexResult) -> str:
        parameters = result.parameters
        lines = [
            f"<b>Analysis region:</b> {str(parameters['analysis_region_role']).upper()}",
            f"<b>Region source:</b> {parameters['analysis_region_source']}",
            f"<b>Region interpretation:</b> {parameters['region_interpretation']}",
            f"<b>Neighborhood radius:</b> {float(parameters['neighborhood_radius_um']):g} µm",
            f"<b>Total region cells:</b> {int(parameters['total_region_cells']):,}",
        ]
        if "tumor_expansion_um" in parameters:
            lines.append(f"<b>Tumor outward distance:</b> {parameters['tumor_expansion_um']:g} µm (not neighborhood radius)")
        lines.extend(result.warnings)
        for population, count in parameters["population_region_counts"].items():
            lines.append(f"<b>{population} region cells:</b> {int(count):,}")
        for category in ("Top enriched", "Most depleted"):
            rows = result.summary.loc[result.summary["Category"].eq(category)]
            lines.append(f"<b>{category} pairs:</b>")
            for row in rows.itertuples(index=False):
                lines.append(f"{row[1]} → {row[2]}: {float(row[3]):.3f}")
        lines.extend(
            [
                "<b>Index interpretation:</b> &gt;1 enriched; ≈1 background-like; &lt;1 depleted.",
                (
                    "<b>Voronoi note:</b> Polygon area reflects local spatial packing: smaller generally means denser "
                    "and larger means sparser. The Voronoi map is visualization only and does not define the "
                    "enrichment index."
                ),
            ]
        )
        return "<br>".join(lines)

    def _task_error(self, message: str, traceback: str) -> None:
        LOGGER.error("Spatial Colocalization Index failed: %s\n%s", message, traceback)
        self.status.setText(f"Spatial Colocalization Index failed: {message}")

    def _task_progress(self, value: int, message: str) -> None:
        self.progress.setValue(value)
        self.status.setText(message)

    def _task_finished(self) -> None:
        self._set_busy(False)
        self.task = None

    def _set_busy(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and self.dataset is not None and self.analysis_region.currentData() is not None)
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self.result is not None)

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; the current Voronoi operation will finish safely.")

    def export_results(self) -> None:
        """Open the shared selective artifact dialog."""

        if self.result is None or self.dataset is None:
            return
        if not validate_result_input(self):
            return
        artifacts = spatial_colocalization_export_artifacts(self.result, self._build_figures(self.result, self.dataset))
        self.export_coordinator.open(
            artifacts,
            default_prefix=timestamped_stem("spatial", "colocalization_index"),
            default_folder=Path(self.dataset.source_path).parent / "exports",
        )

    def _refresh_visible_plot(self, _index: int) -> None:
        for widget in (self.neighborhood_map, self.enrichment_heatmap):
            if widget.isVisible():
                widget.schedule_refresh()
