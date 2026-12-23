"""Ripley-based spatial point-pattern analysis page."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from html import escape
from pathlib import Path
from threading import Event
from typing import Literal, cast

import pandas as pd
from matplotlib.figure import Figure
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

from spatial_protein_app.analysis.point_pattern import PointPatternConfig, generate_window_radii, run_point_pattern
from spatial_protein_app.models.cpcf_results import CPCFConfig, CPCFResult
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.local_association_results import LocalAssociationConfig, LocalAssociationResult
from spatial_protein_app.models.point_pattern_results import PointPatternResult
from spatial_protein_app.services.export_artifact_providers import point_pattern_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.cpcf_panel import CPCFPanel
from spatial_protein_app.ui.deferred_results import clear_result_display, reset_result_display, result_input_key, validate_result_input
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.local_association_panel import LocalAssociationPanel
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.population_multiselect import CellTypeSingleSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import (
    coordinate_unit_label,
    make_combo_layout_compact,
    populate_phenotype_sources,
    populate_population_combo,
    selected_population,
)
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.point_pattern_plots import (
    build_point_pattern_figures,
)

LOGGER = logging.getLogger("spatial_protein_app.ui.point_pattern")


class PointPatternPanel(QWidget):
    """Run common-window 2D Self/Cross-K or unchanged legacy 3D L in a worker."""

    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, method_panels=None) -> None:
        super().__init__(parent)
        self.card_native = method_panels is not None
        self._method_panels = method_panels
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: PointPatternResult | LocalAssociationResult | CPCFResult | None = None
        self.task: CancellableTask | None = None
        self._dataset_generation = 0
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        self.ripley_page = QWidget(self)
        root = QVBoxLayout(self.ripley_page)
        root.setContentsMargins(0, 0, 0, 0)
        parameters = QGroupBox("Point-pattern parameters")
        grid = ParameterGrid(parameters, native=self.card_native)
        self.sample = QComboBox()
        self.phenotype_source = QComboBox()
        self.population = CellTypeSingleSelect()
        self.target_population = CellTypeSingleSelect()
        self._previous_population_value: object = None
        self.dimensions = QComboBox()
        self.dimensions.addItem("2D XY", "2d")
        self.dimensions.addItem("3D XYZ", "3d")
        self.beginning_distance = QDoubleSpinBox()
        self.beginning_distance.setRange(0.0, 1e9)
        self.beginning_distance.setDecimals(6)
        self.beginning_distance.setValue(5.0)
        self.maximum_distance = QDoubleSpinBox()
        self.maximum_distance.setRange(1e-9, 1e9)
        self.maximum_distance.setDecimals(6)
        self.maximum_distance.setValue(300.0)
        self.search_step = QDoubleSpinBox()
        self.search_step.setRange(0.000001, 1e9)
        self.search_step.setDecimals(6)
        self.search_step.setValue(10.0)
        self.search_step.setToolTip("Physical radius increment; includes 0 and maximum (short final interval if needed).")
        self.marker_size = QDoubleSpinBox()
        self.marker_size.setRange(0.1, 1000.0)
        self.marker_size.setValue(5.0)
        self.marker_size.setToolTip("Scatter marker area in points²; display only, not cell diameter or K statistics.")
        self.distance_steps = QSpinBox()
        self.distance_steps.setRange(1, 100_000)
        self.distance_steps.setValue(30)
        self.method = QComboBox(self)
        self.method.addItem("Ripley K(r) — 2D Self/Cross", "ripley_l")
        self.method.addItem("局部空间关联 / Local pair mixing (2D)", "local_pair_mixing")
        self.method.addItem("交叉对相关函数 / CPCF g(r) (2D)", "cpcf")
        if not self.card_native:
            method_bar = QHBoxLayout()
            method_bar.addWidget(QLabel("Method"))
            method_bar.addWidget(self.method, 1)
            outer.addLayout(method_bar)
        else:
            self.method.hide()
        for combo in (self.sample, self.phenotype_source, self.population, self.target_population, self.dimensions, self.method):
            make_combo_layout_compact(combo)
        for spin in (self.beginning_distance, self.maximum_distance):
            spin.setMaximumWidth(220)
        self.distance_steps.setMaximumWidth(220)
        grid.addWidget(QLabel("Cell type A"), 0, 0)
        grid.addWidget(self.population, 0, 1)
        grid.addWidget(QLabel("Cell type B"), 0, 2)
        grid.addWidget(self.target_population, 0, 3)
        grid.addWidget(QLabel("Maximum search distance"), 0, 4)
        grid.addWidget(self.maximum_distance, 0, 5)
        grid.addWidget(QLabel("Sample"), 1, 0)
        grid.addWidget(self.sample, 1, 1)
        grid.addWidget(QLabel("Search step"), 1, 2)
        grid.addWidget(self.search_step, 1, 3)
        grid.addWidget(QLabel("Cell point size (pt²)"), 1, 4)
        grid.addWidget(self.marker_size, 1, 5)
        grid.addWidget(QLabel("Cell type source"), 2, 0)
        grid.addWidget(self.phenotype_source, 2, 1)
        grid.addWidget(QLabel("Dimensions"), 2, 2)
        grid.addWidget(self.dimensions, 2, 3)
        self.legacy_beginning_label = QLabel("Legacy/3D beginning distance")
        self.legacy_steps_label = QLabel("Legacy/3D interval count")
        grid.addWidget(self.legacy_beginning_label, 3, 0)
        grid.addWidget(self.beginning_distance, 3, 1)
        grid.addWidget(self.legacy_steps_label, 3, 2)
        grid.addWidget(self.distance_steps, 3, 3)
        self.radius_note = QLabel()
        self.radius_note.setWordWrap(True)
        grid.addWidget(self.radius_note, 4, 0, 1, 6)
        grid.finish([("细胞类型 A", self.population), ("细胞类型 B", self.target_population),
            ("最大搜索距离", self.maximum_distance), ("计算步长", self.search_step), ("细胞点面积（仅显示）", self.marker_size),
            ("样本", self.sample), ("CellType 字段", self.phenotype_source), ("维度", self.dimensions),
            (self.legacy_beginning_label, self.beginning_distance), (self.legacy_steps_label, self.distance_steps)])
        root.addWidget(parameters)

        actions = QHBoxLayout()
        self.run_button = QPushButton("Run Analysis")
        self.cancel_button = QPushButton("Cancel")
        self.export_button = QPushButton("Export...")
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.export_button.setToolTip("Select point-pattern files to export")
        self.progress = QProgressBar()
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel("Import data to enable point-pattern analysis.")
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
        self.ripley_l_plot = ResponsiveFigureWidget()
        self.table_model = DataFrameTableModel()
        self.statistics_table = QTableView()
        self.statistics_table.setModel(self.table_model)
        self.statistics_table.setAlternatingRowColors(True)
        statistics_page = QWidget()
        statistics_layout = QVBoxLayout(statistics_page)
        table_note = QLabel("Values retain float64 precision. Select Statistics CSV in Export Results when needed.")
        table_note.setWordWrap(True)
        statistics_layout.addWidget(table_note)
        statistics_layout.addWidget(self.statistics_table, 1)
        self.results_tabs.addTab(overview_page, "Overview")
        self.results_tabs.addTab(self.spatial_plot, "Spatial map")
        # Preserve the historical widget handle, not an extra duplicate page.
        self.results_tabs.addTab(self.ripley_l_plot, "Ripley's K(r)")
        self.results_tabs.addTab(statistics_page, "Statistics table")
        root.addWidget(self.results_tabs, 1)
        outer.addWidget(self.ripley_page, 1)
        self.local_panel = self._method_panels[0] if self.card_native else LocalAssociationPanel(self.task_runner, self)
        if not self.card_native:
            outer.addWidget(self.local_panel, 1)
            self.local_panel.hide()
        self.local_panel.result_ready.connect(self._local_complete)
        self.local_panel.result_invalidated.connect(self._local_invalidated)
        self.cpcf_panel = self._method_panels[1] if self.card_native else CPCFPanel(self.task_runner, self)
        if not self.card_native:
            outer.addWidget(self.cpcf_panel, 1)
            self.cpcf_panel.hide()
        self.cpcf_panel.result_ready.connect(self._cpcf_complete)
        self.cpcf_panel.result_invalidated.connect(self._cpcf_invalidated)
        self.method.currentIndexChanged.connect(self._method_changed)

        self.phenotype_source.currentIndexChanged.connect(self._refresh_populations)
        self.sample.currentIndexChanged.connect(self._refresh_populations)
        self.population.currentIndexChanged.connect(self._sync_self_target)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.results_tabs.currentChanged.connect(self._refresh_visible_plot)
        for spin in (self.beginning_distance, self.maximum_distance, self.distance_steps, self.search_step):
            spin.valueChanged.connect(self._update_parameter_note)
        self.dimensions.currentIndexChanged.connect(self._update_parameter_note)
        self._update_parameter_note()

    def _cpcf_complete(self, result: CPCFResult) -> None:
        if self.method.currentData() == "cpcf":
            self.result = result
            self.result_ready.emit(result)

    def _cpcf_invalidated(self) -> None:
        if self.method.currentData() == "cpcf":
            self.result = None
            self.result_invalidated.emit()

    def _local_complete(self, result: LocalAssociationResult) -> None:
        if self.method.currentData() == "local_pair_mixing":
            self.result = result
            self.result_ready.emit(result)

    def _local_invalidated(self) -> None:
        if self.method.currentData() == "local_pair_mixing":
            self.result = None
            self.result_invalidated.emit()

    def _method_changed(self) -> None:
        if self.card_native:
            # Legacy handle remains, but separately mounted Methods cannot
            # invalidate or hide each other's controls/results.
            self.method.setCurrentIndex(0)
            return
        # No old-method figure/result can be relabelled or accepted by a late Worker.
        self._dataset_generation += 1
        if self.task is not None:
            self.task.cancel()
        self.task, self.result = None, None
        self.local_panel.invalidate()
        self.cpcf_panel.invalidate()
        for widget in (self.spatial_plot, self.ripley_l_plot):
            for viewer in widget.open_figure_button.open_viewers:
                viewer.close()
            widget.canvas.figure.clear()
            widget.canvas.draw_idle()
            widget.open_figure_button.set_figure_available(False)
        self.table_model.set_frame(pd.DataFrame())
        self.overview.setText("Method changed; run to generate a new result.")
        self._set_busy(False)
        local = self.method.currentData() == "local_pair_mixing"
        cpcf = self.method.currentData() == "cpcf"
        self.ripley_page.setVisible(not local and not cpcf)
        self.local_panel.setVisible(local)
        self.cpcf_panel.setVisible(cpcf)
        self.result_invalidated.emit()

    def _update_parameter_note(self) -> None:
        spacing = (self.maximum_distance.value() - self.beginning_distance.value()) / self.distance_steps.value()
        is_2d = self.dimensions.currentData() == "2d"
        self.method.setItemText(0, "Ripley K(r) — 2D Self/Cross" if is_2d else "Ripley L — 3D compatibility")
        self.target_population.setEnabled(is_2d)
        self.search_step.setEnabled(is_2d)
        self.marker_size.setEnabled(is_2d)
        for widget in (self.beginning_distance, self.distance_steps, self.legacy_beginning_label, self.legacy_steps_label):
            widget.setVisible(not is_2d)
        unit = coordinate_unit_label(self.dataset.coordinate_unit) if self.dataset is not None else "coordinate units"
        if is_2d:
            try:
                radii = generate_window_radii(self.maximum_distance.value(), self.search_step.value())
                note = f"0–{self.maximum_distance.value():g} {unit}; physical step {self.search_step.value():g}; {len(radii)} radii. "
            except ValueError as error:
                note = str(error) + " "
            self.radius_note.setText(note + "A=B: Self-K; A≠B: Cross-K. W: Tissue → all-Sample-cell bbox proxy. "
                                    "Strict distance < r; point size is display-only. Legacy K/L grid is retained separately.")
            return
        self.radius_note.setText(
            f"Radius spacing: {spacing:g} {unit}; {self.distance_steps.value() + 1} radii (intervals + 1). "
            + ("Single population; selected-cell bbox; no edge correction."
               if is_2d else "Legacy CytoMAP-compatible values; not standard 3D K/L.")
        )

    def set_dataset(self, dataset: SpatialDataset, *, bind_children=True) -> None:
        """Replace the dataset and invalidate any stale task or result."""

        reset_result_display(self)

        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._dataset_generation += 1
        self.dataset = dataset
        self.result = None
        if bind_children:
            self.local_panel.set_dataset(dataset)
            self.cpcf_panel.set_dataset(dataset)
        for widget in (self.spatial_plot, self.ripley_l_plot):
            for viewer in widget.open_figure_button.open_viewers:
                viewer.close()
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
        self.beginning_distance.setSuffix(f" {unit}")
        self.maximum_distance.setSuffix(f" {unit}")
        self.search_step.setSuffix(f" {unit}")
        self._update_parameter_note()
        self.table_model.set_frame(pd.DataFrame())
        self._set_busy(False)
        self.status.setText("Choose one Sample, A/B types and search step, then click Run Analysis.")

    def _refresh_populations(self) -> None:
        if self.dataset is None:
            return
        column = str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() is not None else None
        frame = self.dataset.frame
        if column not in frame.columns:
            column = None
        sample_column = self.dataset.field_mapping.get("sample_id")
        if sample_column:
            frame = frame.loc[frame[sample_column].astype(str).eq(str(self.sample.currentData()))]
        subset = replace(self.dataset, frame=frame)
        self.population.blockSignals(True)
        populate_population_combo(self.population, subset, column)
        populate_population_combo(self.target_population, subset, column)
        self._previous_population_value = self.population.currentData()
        self.population.blockSignals(False)

    def _sync_self_target(self) -> None:
        # Keep a Self selection paired while A changes; an already different B
        # stays untouched. This does not change any previously captured Result.
        if self.target_population.currentData() == self._previous_population_value:
            self.target_population.setCurrentIndex(self.target_population.findData(self.population.currentData()))
        self._previous_population_value = self.population.currentData()

    def analysis_config(self, *, sample_id: str | None = None,
                        method_id: str | None = None) -> PointPatternConfig | LocalAssociationConfig | CPCFConfig:
        """Freeze the same 6.3 configuration for a single Run and Batch capture."""
        method = self.method.currentData() if method_id is None else method_id
        if method == "local_pair_mixing":
            return self.local_panel.analysis_config(sample_id=sample_id)
        if method == "cpcf":
            return self.cpcf_panel.analysis_config(sample_id=sample_id)
        column = str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() is not None else None
        dimensions = cast(Literal["2d", "3d"], self.dimensions.currentData())
        if dimensions == "2d":
            generate_window_radii(self.maximum_distance.value(), self.search_step.value())
        elif self.maximum_distance.value() <= self.beginning_distance.value():
            raise ValueError("Maximum distance must be greater than beginning distance.")
        return PointPatternConfig(
            population=selected_population(column, self.population),
            sample_id=sample_id if sample_id is not None else str(self.sample.currentData()), dimensions=dimensions,
            beginning_distance=self.beginning_distance.value(), maximum_distance=self.maximum_distance.value(),
            number_of_distance_steps=self.distance_steps.value(),
            target_population=selected_population(column, self.target_population) if dimensions == "2d" else None,
            search_step=self.search_step.value() if dimensions == "2d" else None, marker_size=self.marker_size.value(),
        )

    def invalidate_parameters(self, *_args) -> None:
        if self.task is not None:
            self.task.cancel()
        self.task = self.result = None
        self._dataset_generation += 1
        if clear_result_display(self):
            for plot in (self.spatial_plot, self.ripley_l_plot):
                plot.canvas.figure.clear()
                plot.canvas.draw_idle()
                plot.open_figure_button.set_figure_available(False)
        self.table_model.set_frame(pd.DataFrame())
        self._set_busy(False)
        self.result_invalidated.emit()

    def run(self) -> None:
        """Submit Ripley calculation and figure construction to a worker."""

        if self.dataset is None:
            return
        if self.method.currentData() == "local_pair_mixing":
            self.local_panel.run()
            return
        if self.method.currentData() == "cpcf":
            self.cpcf_panel.run()
            return
        try:
            config = self.analysis_config()
        except ValueError as error:
            self.status.setText(str(error))
            return
        generation = self._dataset_generation
        dataset = self.dataset
        frozen_input = result_input_key(self)

        def work(cancel: Event, progress: Callable[[int, str], None]) -> object:
            result = run_point_pattern(dataset, config, cancel_event=cancel, progress=progress)
            if cancel.is_set():
                return generation, None, None
            figures = self._build_figures(result, dataset.coordinate_unit)
            return generation, result, figures

        self._set_busy(True)
        self.progress.setValue(0)
        # Connect every terminal signal before this page starts its task. A
        # very fast legacy run can finish between submit() and the connections.
        pool = getattr(self.task_runner, "pool", None)
        # Keep the submit-only contract for injected/deferred schedulers; the
        # formal TaskRunner exposes the pool so this page can connect first.
        task = CancellableTask(work) if pool is not None else self.task_runner.submit(work)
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
        if pool is not None:
            pool.start(task)

    @staticmethod
    def _build_figures(result: PointPatternResult, coordinate_unit: str) -> dict[str, Figure]:
        # Keep the old call signature for compatibility; the Result owns units.
        return build_point_pattern_figures(result)

    def _task_complete(self, value: object) -> None:
        generation, result, figures = value
        if generation != self._dataset_generation or result is None:
            return
        self.result = result
        window_mode = not result.window_statistics.empty
        self.table_model.set_frame(result.window_statistics if window_mode else result.statistics)
        self.spatial_plot.set_figure(figures["spatial_radius_map" if window_mode else "spatial_map"])
        is_2d = result.parameters["dimensions"] == "2d"
        curve = "ripley_k_window" if window_mode else ("ripley_k" if is_2d else "ripley_l")
        self.ripley_l_plot.set_figure(figures[curve])
        self.results_tabs.setTabText(2, "Ripley's K(r)" if is_2d else "L(r) and L(r)-r · 3D compatibility")
        if window_mode:
            self._show_window_result(result)
            return
        row = result.summary.iloc[0]
        unit = coordinate_unit_label(str(result.parameters["coordinate_unit"]))
        warning_text = "<br>".join(result.warnings) if result.warnings else "None"
        compatibility = (
            "<b>Calculation:</b> CytoMAP-compatible; not a canonical 3D Ripley L statistic.<br>"
            if result.parameters["analysis_definition"] == "cytomap_compatible"
            else "<b>Calculation:</b> 2D self-K, K=A·C/[n(n−1)]=πL²; reference πr²; no edge correction.<br>"
        )
        self.overview.setText(
            f"<b>Sample:</b> {row['sample_id']} | <b>Population:</b> {row['population']} | "
            f"<b>Valid cells:</b> {int(row['valid_cells']):,}<br>"
            f"<b>Dimensions:</b> {row['dimensions']} | <b>Coordinate unit:</b> {unit} | "
            f"<b>Radii:</b> {result.parameters['beginning_distance']:g}–{result.parameters['maximum_distance']:g} "
            f"in {result.parameters['number_of_distance_steps']} steps "
            f"({result.parameters['number_of_radii']} evaluated)<br>"
            f"<b>Bounding region:</b> {row['bounding_region']} | "
            f"<b>Bounding {result.parameters['bounding_measure_kind']}:</b> {row['bounding_measure']:.10g}<br>"
            f"<b>Pair condition:</b> distance &lt; radius | <b>Primary result:</b> {'2D K(r)' if is_2d else 'Legacy 3D L'} | "
            "<b>Edge correction:</b> none<br>"
            f"<b>Maximum L(r)-r:</b> {row['maximum_L_minus_r']:.10g} at r={row['radius_at_maximum']:.10g} | "
            f"<b>Minimum L(r)-r:</b> {row['minimum_L_minus_r']:.10g}<br>"
            f"{compatibility}<b>Warnings:</b> {warning_text}<br>"
            "Deviation from the reference is descriptive, not statistical significance. "
            "L(r), L(r)-r and pair counts remain in the table and exports; legacy L figures are separately selectable. "
            "No confidence envelope or significance test is calculated; spatial pattern does not prove biological interaction."
        )
        self.results_tabs.setCurrentIndex(2 if is_2d else 0)
        self.export_button.setEnabled(True)
        self.status.setText(f"Point-pattern analysis complete: {len(result.statistics)} radii, {len(result.population_cells):,} cells.")
        self.result_ready.emit(result)

    def _show_window_result(self, result: PointPatternResult) -> None:
        """Describe the captured common-window experiment, never current controls."""
        p = result.parameters
        unit = escape(coordinate_unit_label(str(p["coordinate_unit"])))
        mode = "Self-K (A=B)" if p["pattern_mode"] == "self" else "Cross-K (A→B)"
        self.overview.setText(
            f"<b>{mode}</b> | Sample: {escape(str(p['sample']))}<br>"
            f"<b>A:</b> {escape(str(p['population_A']))} (n={p['n_A']:,}) | "
            f"<b>B:</b> {escape(str(p['population_B']))} (n={p['n_B']:,})<br>"
            f"<b>Common W:</b> {escape(str(p['window_source']))}; {p['window_area']:.10g} {unit}²; "
            f"{p['window_component_count']} polygon(s), {p['window_hole_count']} hole(s).<br>"
            f"<b>Radii:</b> 0–{p['window_maximum_distance']:g} {unit}, step {p['search_step']:g}; "
            f"{p['window_number_of_radii']} radii (maximum included, short final interval if needed).<br>"
            "K=area(W)×pair count / " + ("[nA(nA−1)]" if p["pattern_mode"] == "self" else "[nA×nB]") + ". "
            "Strict distance &lt; r; reference πr². No edge correction or significance test.<br>"
            f"<b>Legacy A-self:</b> {escape(str(p['legacy_status']))}. "
            "Old bbox K/L and their radius grid remain separate from the common-window result.<br>"
            f"<b>Warnings:</b> {'<br>'.join(escape(w) for w in result.warnings)}"
        )
        self.results_tabs.setCurrentIndex(2)
        self.export_button.setEnabled(True)
        self.status.setText(f"{mode} complete: nA={p['n_A']:,}, nB={p['n_B']:,}; "
                            f"{p['window_number_of_radii']} radii; {p['window_source']}.")
        self.result_ready.emit(result)

    def _task_error(self, message: str, traceback: str) -> None:
        LOGGER.error("Point-pattern analysis failed: %s\n%s", message, traceback)
        self.status.setText(f"Point-pattern analysis failed: {message}")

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
        """Request cooperative cancellation of the current cKDTree operation."""

        if self.method.currentData() == "cpcf":
            self.cpcf_panel.cancel()
            return
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; the current cKDTree operation will finish safely.")

    def export_results(self) -> None:
        """Open the shared selective Export Results dialog."""

        if self.result is None or self.dataset is None:
            return
        if not validate_result_input(self):
            return
        if self.method.currentData() == "local_pair_mixing":
            self.local_panel.export_results()
            return
        if self.method.currentData() == "cpcf":
            self.cpcf_panel.export_results()
            return
        result = self.result
        coordinate_unit = str(result.parameters["coordinate_unit"])
        figures = self._build_figures(result, coordinate_unit)
        artifacts = point_pattern_export_artifacts(result, figures)
        self.export_coordinator.open(
            artifacts,
            default_prefix=timestamped_stem(str(result.parameters["sample"]), "point_pattern"),
            default_folder=Path(self.dataset.source_path).parent / "exports",
        )

    def _refresh_visible_plot(self, _index: int) -> None:
        for widget in (self.spatial_plot, self.ripley_l_plot):
            if widget.isVisible():
                widget.schedule_refresh()
