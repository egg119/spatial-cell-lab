"""Formal Phase 2B bidirectional cell-colocalization page."""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.cell_connections import run_cell_connections
from spatial_protein_app.analysis.colocalization import (
    ColocalizationConfig,
    compute_population_correlation_matrix,
    run_colocalization,
)
from spatial_protein_app.analysis.neighborhood import NeighborhoodConfig, run_neighborhood
from spatial_protein_app.analysis.populations import population_values
from spatial_protein_app.models.cell_connection_results import CellConnectionConfig, CellConnectionResult
from spatial_protein_app.models.cell_graph_results import CellGraphConfig
from spatial_protein_app.models.colocalization_results import (
    ColocalizationResult,
    NeighborhoodCorrelationMatrixResult,
)
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.services.export_artifact_providers import cell_connection_export_artifacts, colocalization_export_artifacts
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
from spatial_protein_app.ui.grid_cooccurrence_panel import GridCooccurrencePanel
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.population_multiselect import CellTypeSingleSelect, PopulationMultiSelect
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
from spatial_protein_app.ui.widgets.spatial_controls import (
    coordinate_unit_label,
    make_combo_layout_compact,
    populate_phenotype_sources,
    populate_population_combo,
    populate_population_list,
    populate_samples,
    selected_population,
    selected_populations,
    selected_samples,
)
from spatial_protein_app.ui.widgets.trspa_layout import ParameterGrid, ResultFlow
from spatial_protein_app.visualization.cell_connection_plots import build_cell_connection_figures, build_hop_comparison
from spatial_protein_app.visualization.phase2b_plots import (
    build_correlation_heatmap,
    build_correlation_scatter,
    build_directional_histograms,
    build_two_population_map,
)

LOGGER = logging.getLogger("spatial_protein_app.ui.colocalization")


class ColocalizationPanel(QWidget):
    """Report several explicit A/B spatial-association metrics without a composite score."""

    result_ready = Signal(object)
    result_invalidated = Signal()

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None, *, card_native=False,
                 grid_panel=None, hop_native=False) -> None:
        super().__init__(parent)
        self.card_native = card_native
        self._separate_grid = grid_panel
        self.hop_native = hop_native
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: ColocalizationResult | None = None
        self.connection_result: CellConnectionResult | None = None
        self.correlation_matrix: NeighborhoodCorrelationMatrixResult | None = None
        self.task: CancellableTask | None = None
        self._dataset_generation = 0
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        parameters = QGroupBox("Colocalization parameters", self)
        self.legacy_parameters = parameters
        grid = QGridLayout(parameters)
        self.samples = QListWidget()
        self.samples.setMaximumHeight(58)
        self.phenotype_source = QComboBox()
        self.population_a = CellTypeSingleSelect()
        self.population_b = CellTypeSingleSelect()
        self.dimensions = QComboBox()
        self.dimensions.addItem("2D XY", "2d")
        self.dimensions.addItem("3D XYZ", "3d")
        self.radius = QDoubleSpinBox()
        self.radius.setRange(1e-6, 1e9)
        self.radius.setDecimals(4)
        self.radius.setValue(50.0)
        self.radius.setMaximumWidth(180)
        self.grid_spacing = QDoubleSpinBox()
        self.grid_spacing.setRange(1e-6, 1e9)
        self.grid_spacing.setDecimals(4)
        self.grid_spacing.setValue(25.0)
        self.grid_spacing.setMaximumWidth(180)
        self.matrix_populations = PopulationMultiSelect()
        self.matrix_populations.setMaximumHeight(104)
        self.matrix_populations.setMaximumWidth(220)
        for combo in (self.phenotype_source, self.population_a, self.population_b, self.dimensions):
            make_combo_layout_compact(combo)
        self.common_parameters = QGroupBox("Analysis")
        common = ParameterGrid(self.common_parameters, native=self.card_native)
        self.analysis_mode = QComboBox(self)
        self.analysis_mode.addItem("细胞连接与 k-hop 邻接 / Cell connections + k-hop", "graph")
        self.analysis_mode.addItem("空间共现与局部关联 / Spatial cooccurrence", "grid")
        if not self.card_native:
            mode_row = QHBoxLayout()
            mode_row.addWidget(QLabel("Analysis mode"))
            mode_row.addWidget(self.analysis_mode, 1)
            root.addLayout(mode_row)
        else:
            self.analysis_mode.hide()
        common.addWidget(QLabel("Cell type source"), 0, 2)
        common.addWidget(self.phenotype_source, 0, 3)
        common.addWidget(QLabel("Samples"), 1, 0)
        common.addWidget(self.samples, 1, 1, 1, 3)
        common.finish([("CellType 字段", self.phenotype_source), ("样本", self.samples)], 2)
        root.addWidget(self.common_parameters)
        grid.addWidget(QLabel("Population A"), 2, 0)
        grid.addWidget(self.population_a, 2, 1)
        grid.addWidget(QLabel("Population B"), 3, 0)
        grid.addWidget(self.population_b, 3, 1)
        grid.addWidget(QLabel("Dimensions"), 4, 0)
        grid.addWidget(self.dimensions, 4, 1)
        grid.addWidget(QLabel("Radius"), 5, 0)
        grid.addWidget(self.radius, 5, 1)
        grid.addWidget(QLabel("Grid spacing"), 6, 0)
        grid.addWidget(self.grid_spacing, 6, 1)
        grid.addWidget(QLabel("Correlation-matrix populations"), 1, 2)
        grid.addWidget(self.matrix_populations, 2, 2, 5, 2)
        root.addWidget(parameters)
        self._build_connection_controls(root)

        self.common_actions = QWidget()
        actions = QHBoxLayout(self.common_actions)
        actions.setContentsMargins(0, 0, 0, 0)
        self.run_button = QPushButton("Run")
        self.run_button.setToolTip("Run colocalization analysis")
        self.cancel_button = QPushButton("Cancel")
        self.export_button = QPushButton("Export...")
        self.export_button.setToolTip("Select colocalization files to export")
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.progress = QProgressBar()
        actions.addWidget(self.run_button)
        actions.addWidget(self.cancel_button)
        actions.addWidget(self.export_button)
        actions.addWidget(self.progress, 1)
        root.addWidget(self.common_actions)
        self.status = QLabel("Import data to enable colocalization analysis.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.export_coordinator = ExportCoordinator(self.task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(
            lambda busy: self.export_button.setEnabled(not busy and self._has_active_result())
        )

        self.results_tabs = ResultFlow()
        self.overview = QLabel("Run the analysis to view results.")
        self.overview.setWordWrap(True)
        overview_page = QWidget()
        overview_layout = QVBoxLayout(overview_page)
        overview_layout.addWidget(self.overview)
        overview_layout.addStretch(1)
        self.nearest_plot = ResponsiveFigureWidget()
        nearest_page = QWidget()
        nearest_layout = QVBoxLayout(nearest_page)
        self.log_distance_axis = QCheckBox("Log X axis / 横轴取 log")
        self.log_distance_axis.toggled.connect(self._refresh_distance_display)
        nearest_layout.addWidget(self.log_distance_axis)
        nearest_layout.addWidget(self.nearest_plot, 1)
        self.neighbor_count_plot = ResponsiveFigureWidget()
        neighbor_count_page = QWidget()
        neighbor_count_layout = QVBoxLayout(neighbor_count_page)
        self.log_neighbor_count_axis = QCheckBox("Log X axis / 横轴取 log")
        self.log_neighbor_count_axis.setToolTip(
            "Use a zero-preserving logarithmic display so zero-neighbor cells remain visible."
        )
        self.log_neighbor_count_axis.toggled.connect(self._refresh_neighbor_count_display)
        neighbor_count_layout.addWidget(self.log_neighbor_count_axis)
        neighbor_count_layout.addWidget(self.neighbor_count_plot, 1)
        self.spatial_plot = ResponsiveFigureWidget()
        correlation_page = QWidget()
        correlation_layout = QVBoxLayout(correlation_page)
        self.correlation_note = QLabel(
            "Neighborhood correlation describes joint enrichment or depletion trends. It does not prove direct contact or causality."
        )
        self.correlation_note.setWordWrap(True)
        correlation_layout.addWidget(self.correlation_note)
        self.correlation_tabs = ResultFlow()
        self.correlation_scatter = ResponsiveFigureWidget()
        self.correlation_heatmap = ResponsiveFigureWidget()
        self.correlation_tabs.addTab(self.correlation_heatmap, "Population matrix")
        self.correlation_tabs.addTab(self.correlation_scatter, "A/B scatter")
        correlation_layout.addWidget(self.correlation_tabs, 1)
        self.table_model = DataFrameTableModel()
        self.table = QTableView()
        self.table.setModel(self.table_model)
        self.table.horizontalHeader().setResizeContentsPrecision(100)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_note = QLabel("Direction is retained explicitly; A→B and B→A are not interchangeable.")
        table_note.setWordWrap(True)
        table_layout.addWidget(table_note)
        table_layout.addWidget(self.table, 1)
        self.results_tabs.addTab(overview_page, "Overview")
        self.results_tabs.addTab(nearest_page, "Nearest distance")
        self.results_tabs.addTab(neighbor_count_page, "Neighbor counts")
        self.results_tabs.addTab(self.spatial_plot, "Spatial map")
        self.results_tabs.addTab(correlation_page, "Correlation")
        self.results_tabs.addTab(table_page, "Table")
        self.connection_plots = {key: ResponsiveFigureWidget() for key in (
            "cell_connections", "contact_boxplot", "contact_composition", "hop_comparison")}
        self.connection_tab_indices = []
        for key, title in zip(self.connection_plots, ("Connections", "Contacts", "Composition", "k-hop"), strict=True):
            page = QWidget()
            layout = QVBoxLayout(page)
            if key == "hop_comparison":
                controls = QHBoxLayout()
                if not self.hop_native:
                    for label, control in (("Show hops 1..", self.hop_display), ("Metric", self.hop_metric),
                                           ("Center", self.hop_center)):
                        controls.addWidget(QLabel(label))
                        controls.addWidget(control)
                    controls.addWidget(self.hop_mode)
                    layout.addLayout(controls)
                self.hop_display.valueChanged.connect(self._refresh_connection_display)
                self.hop_metric.currentIndexChanged.connect(self._refresh_connection_display)
                self.hop_center.currentIndexChanged.connect(self._refresh_connection_display)
                self.hop_mode.currentIndexChanged.connect(self._refresh_connection_display)
                # Many CellTypes must stay readable rather than squeezing all
                # matrices into the short result pane. No data are omitted.
                self.hop_scroll = QScrollArea()
                self.hop_scroll.setWidgetResizable(True)
                self.hop_scroll.setWidget(self.connection_plots[key])
                self.connection_plots[key].canvas.installEventFilter(self)
                layout.addWidget(self.hop_scroll, 1)
                if self.hop_native:
                    self.connection_plots[key].open_figure_button.scroll_viewer = True
            else:
                layout.addWidget(self.connection_plots[key], 1)
            self.connection_tab_indices.append(self.results_tabs.addTab(page, title))
        self.connection_table_selector = QComboBox()
        for name in ("Degree summary", "Contact Q / pooled P", "Hop summary", "Per-cell degree"):
            self.connection_table_selector.addItem(name)
        self.connection_table_model = DataFrameTableModel()
        self.connection_table = QTableView()
        self.connection_table.setModel(self.connection_table_model)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.addWidget(self.connection_table_selector)
        table_layout.addWidget(QLabel("Preview: first 5,000 rows; complete per-cell counts/proportions are available in Export CSV."))
        table_layout.addWidget(self.connection_table, 1)
        self.connection_tab_indices.append(self.results_tabs.addTab(table_page, "Connection tables"))
        self.connection_table_selector.currentIndexChanged.connect(self._refresh_connection_table)
        root.addWidget(self.results_tabs, 1)
        self.grid_panel = self._separate_grid or GridCooccurrencePanel(self.task_runner, self)
        if self._separate_grid is None:
            self.grid_panel.result_ready.connect(self.result_ready)
            self.grid_panel.result_invalidated.connect(
                lambda: self.result_invalidated.emit() if self.analysis_mode.currentData() == "grid" else None)
            if not self.card_native:
                root.addWidget(self.grid_panel, 1)
            else:
                self.grid_panel.hide()

        self.phenotype_source.currentIndexChanged.connect(self._refresh_populations)
        self.radius.valueChanged.connect(lambda value: self.grid_spacing.setValue(value / 2.0))
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        self.results_tabs.currentChanged.connect(self._refresh_visible_plot)
        self.correlation_tabs.currentChanged.connect(self._refresh_visible_plot)
        self.result_ready.connect(self._show_own_result)
        self.analysis_mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

    def _build_connection_controls(self, root: QVBoxLayout) -> None:
        self.connection_parameters = QGroupBox("Cell connections — 2D graph / shortest topological hops")
        grid = ParameterGrid(self.connection_parameters, native=self.card_native)
        self.participating_types, self.center_types = PopulationMultiSelect(), PopulationMultiSelect()
        grid.addWidget(QLabel("Participating types (topology; default all)"), 0, 0, 1, 2)
        grid.addWidget(QLabel("Statistical center types (subset; does not rebuild topology)"), 0, 2, 1, 3)
        grid.addWidget(self.participating_types, 1, 0, 1, 2)
        grid.addWidget(self.center_types, 1, 2, 1, 3)
        self.graph_method = QComboBox()
        self.graph_method.addItem("Delaunay (2D)", "delaunay")
        self.graph_method.addItem("KNN-union (undirected)", "knn")
        self.graph_k = QSpinBox()
        self.graph_k.setRange(1, 64)
        self.graph_k.setValue(10)
        self.graph_k.setEnabled(False)
        self.graph_min = QDoubleSpinBox()
        self.graph_min.setRange(0, 1e9)
        self.graph_min.setDecimals(4)
        self.graph_max = QLineEdit()
        self.graph_max.setPlaceholderText("Empty = no upper limit")
        self.graph_point_size = QDoubleSpinBox()
        self.graph_point_size.setRange(.1, 1000)
        self.graph_point_size.setValue(15)
        self.graph_point_size.setSuffix(" pt²")
        self.graph_point_size.setToolTip("Base area in pt²; dense maps multiply it by min(1, 2000/shown nodes). "
                                         "Display only, not physical cell size or a TR-Spa conversion.")
        self.graph_note = QLabel("No ROI: all eligible cells in each selected Sample. Hops 1, 2, 3 are computed together. "
                                "Exact h ≠ cumulative ≤h; graph contacts ≠ membrane contacts.")
        self.graph_note.setWordWrap(True)
        hop_owner = self.connection_parameters if self.hop_native else None
        self.hop_display = QSpinBox(hop_owner)
        self.hop_display.setRange(1, 3)
        self.hop_display.setValue(3)
        self.hop_metric = QComboBox(hop_owner)
        self.hop_metric.addItem("Mean neighbor count", "count")
        self.hop_metric.addItem("Mean-cell proportion (nonempty only)", "proportion")
        self.hop_center = CellTypeSingleSelect(hop_owner)
        self.hop_center.addItem("All center types (separate matrices)", None)
        make_combo_layout_compact(self.hop_center)
        self.hop_mode = QComboBox(hop_owner)
        self.hop_mode.addItem("Exact + cumulative", "both")
        self.hop_mode.addItem("Exact h-hop", "exact")
        self.hop_mode.addItem("Cumulative ≤h-hop", "cumulative")
        self.excluded_types = PopulationMultiSelect(self.connection_parameters, selection_label="排除类别")
        self.excluded_types.empty_tag.setText("可不选；所选类别不参与建图和统计")
        self.excluded_types.hide()
        if self.hop_native:
            for control in (self.hop_display, self.hop_metric, self.hop_center, self.hop_mode):
                control.hide()
        controls = (("Method", self.graph_method), ("KNN K", self.graph_k), ("Min edge length (inclusive)", self.graph_min),
                    ("Max edge length (inclusive)", self.graph_max), ("Point area (display only)", self.graph_point_size))
        for column, (label, widget) in enumerate(controls):
            grid.addWidget(QLabel(label), 2, column)
            grid.addWidget(widget, 3, column)
        grid.addWidget(self.graph_note, 4, 0, 1, 5)
        if self.hop_native:
            self.hop_mode.setCurrentIndex(self.hop_mode.findData("cumulative"))
            grid.finish([("选择分析的细胞类别", self.participating_types), ("排除类别（不参与建图和统计）", self.excluded_types),
                         ("邻域连接范围 k（累计至 h 跳）", self.hop_display), ("邻接网络", self.graph_method)], 2)
            self.graph_method.setToolTip("KNN为原无向union，建图邻居数固定10；这里的k只控制最大hop，二者不混用。")
            self.excluded_types.itemChanged.connect(self._invalidate_connections)
        else:
            grid.finish([("参与建图的细胞类型", self.participating_types), ("统计中心细胞类型", self.center_types),
                ("建图方法", self.graph_method), ("KNN 邻居数", self.graph_k), ("最小边长（含边界）", self.graph_min),
                ("最大边长（留空不限）", self.graph_max), ("细胞点面积（仅显示）", self.graph_point_size)], 2)
        root.addWidget(self.connection_parameters)
        self.graph_method.currentIndexChanged.connect(lambda: self.graph_k.setEnabled(self.graph_method.currentData() == "knn"))
        self.graph_method.currentIndexChanged.connect(self._invalidate_connections)
        for widget in (self.graph_min, self.graph_k):
            widget.valueChanged.connect(self._invalidate_connections)
        self.graph_max.textChanged.connect(self._invalidate_connections)
        self.graph_point_size.valueChanged.connect(self._refresh_connection_display)
        self.participating_types.itemChanged.connect(self._invalidate_connections)
        self.center_types.itemChanged.connect(self._invalidate_connections)
        self.samples.itemChanged.connect(self._invalidate_connections)

    def _has_active_result(self) -> bool:
        return self.connection_result is not None if self.analysis_mode.currentData() == "graph" else self.result is not None

    def _mode_changed(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.task = None
            self._dataset_generation += 1
        graph_mode = self.analysis_mode.currentData() == "graph"
        grid_mode = self.analysis_mode.currentData() == "grid"
        if not self.card_native:
            if self.grid_panel.task is not None:
                self.grid_panel.invalidate()
            self.grid_panel.setVisible(grid_mode)
        self.common_parameters.setVisible(not grid_mode)
        self.common_actions.setVisible(not grid_mode)
        self.status.setVisible(not grid_mode)
        # A mode transition only configures pages. Revealing a multi-canvas
        # flow here polishes a half-updated layout inside currentIndexChanged.
        # Like the formal cards, show it only after the result is installed.
        self.results_tabs.hide()
        self.connection_parameters.setVisible(graph_mode)
        self.legacy_parameters.setVisible(not graph_mode and not grid_mode)
        for i in range(6):
            self.results_tabs.setTabVisible(i, not graph_mode)
        for i in self.connection_tab_indices:
            self.results_tabs.setTabVisible(i, graph_mode)
        self.results_tabs.setCurrentIndex(self.connection_tab_indices[0] if graph_mode else 0)
        self._set_busy(False)
        self.result_invalidated.emit()

    def _show_own_result(self, _result: object) -> None:
        # grid_panel forwards result_ready for compatibility; it must not
        # reveal this controller's unrelated connection/legacy result flow.
        if self.analysis_mode.currentData() != "grid":
            self.results_tabs.show_result(_result)

    def enable_legacy_compatibility(self) -> None:
        """Explicit developer/test opt-in only; no legacy entry in the formal UI."""
        if self.analysis_mode.findData("legacy") < 0:
            self.analysis_mode.addItem("Legacy compatibility (distance/radius/Pearson)", "legacy")
        self.analysis_mode.setCurrentIndex(self.analysis_mode.findData("legacy"))

    def _invalidate_connections(self, *_args: object) -> None:
        if self.task is not None and self.analysis_mode.currentData() == "graph":
            self.task.cancel()
            self.task = None
            self._dataset_generation += 1
        self.connection_result = None
        if hasattr(self, "connection_plots"):
            if clear_result_display(self):
                for widget in self.connection_plots.values():
                    widget.canvas.figure.clear()
                    widget.canvas.draw_idle()
                    widget.open_figure_button.set_figure_available(False)
            self.connection_table_model.set_frame(pd.DataFrame())
        if hasattr(self, "export_button") and self.analysis_mode.currentData() == "graph":
            self._set_busy(False)
            self.status.setText("Connection parameters changed; click Run to compute a new frozen result.")
            self.result_invalidated.emit()

    def connection_config(self, *, sample_id: str | None = None) -> CellConnectionConfig:
        if self.dataset is None:
            raise ValueError("Import a dataset first.")
        samples = (sample_id,) if sample_id is not None else tuple(selected_samples(self.samples))
        if not samples:
            raise ValueError("Select at least one Sample.")
        column = str(self.phenotype_source.currentData() or "")
        participating = tuple(str(p.value) for p in selected_populations(self.participating_types, column))
        centers = tuple(str(p.value) for p in selected_populations(self.center_types, column))
        if self.hop_native:
            excluded = {str(p.value) for p in selected_populations(self.excluded_types, column)}
            participating = tuple(value for value in participating if value not in excluded)
            centers = participating
        if not participating or not centers:
            raise ValueError("Select participating types and statistical center types.")
        if not set(centers) <= set(participating):
            raise ValueError("Statistical center types must be a subset of participating types; uncheck excluded centers explicitly.")
        maximum = "" if self.hop_native else self.graph_max.text().strip()
        max_length = float(maximum) if maximum else None
        if max_length is not None and (not np.isfinite(max_length) or max_length < self.graph_min.value()):
            raise ValueError("Maximum edge length must be finite and >= minimum (inclusive).")
        # User-confirmed 5.3 UI policy: never infer Tissue/ECM or another ROI.
        # M2's independent backend ROI support remains unchanged.
        return CellConnectionConfig(graph=CellGraphConfig(method=str(self.graph_method.currentData()),
            k=10 if self.hop_native else self.graph_k.value(),
            min_length=0 if self.hop_native else self.graph_min.value(), max_length=max_length, cell_type_column=column, sample_ids=samples,
            participating_types=participating, roi_by_sample=None), center_types=centers,
            point_size=self.graph_point_size.value(), display_hop=self.hop_display.value(),
            display_metric="count" if self.hop_native else str(self.hop_metric.currentData()),
            display_center=None if self.hop_native else self.hop_center.currentData(),
            display_mode="cumulative" if self.hop_native else str(self.hop_mode.currentData()))

    def _run_connections(self) -> None:
        try:
            config = self.connection_config()
        except (ValueError, TypeError) as error:
            self.status.setText(str(error))
            return
        dataset = self.dataset
        generation = self._dataset_generation
        self._invalidate_connections()

        def work(cancel: Event, progress: Callable[[int, str], None]) -> object:
            result = run_cell_connections(dataset, config, cancel_event=cancel,
                progress=lambda value, message: progress(int(value * .9), message))
            if cancel.is_set():
                return None
            figures = build_cell_connection_figures(result)
            progress(100, "Cell connections + k-hop complete")
            return {"generation": generation, "result": result, "figures": figures}

        self._start_task(work)

    def _refresh_connection_display(self, *_args: object) -> None:
        if defer_parameter_redraw(self):
            return
        result = self.connection_result
        if result is None:
            return
        parameters = deepcopy(result.parameters)
        parameters["display"].update(point_size=self.graph_point_size.value(), display_hop=self.hop_display.value(),
                                     display_metric=self.hop_metric.currentData(), display_center=self.hop_center.currentData(),
                                     display_mode=self.hop_mode.currentData())
        self.connection_result = replace(result, parameters=parameters)
        figure = build_hop_comparison(self.connection_result)
        self._set_hop_figure(figure)
        from spatial_protein_app.visualization.cell_connection_plots import build_connection_map
        self.connection_plots["cell_connections"].set_figure(build_connection_map(self.connection_result))

    def _refresh_connection_table(self, *_args: object) -> None:
        if self.connection_result is None:
            return
        result = self.connection_result
        table = (result.degree_summary, result.contact_summary, result.hop_summary, result.degree_table)[
            self.connection_table_selector.currentIndex()]
        self.connection_table_model.set_frame(table.head(5000))

    def _set_hop_figure(self, figure: Figure) -> None:
        widget = self.connection_plots["hop_comparison"]
        widget.setMinimumHeight(max(340, int(figure.get_figheight() * figure.dpi) + 48))
        widget.set_figure(figure)

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        # Matplotlib consumes wheel events on the canvas. In this one tall,
        # scrollable result page, route normal wheel input to the scroll bar;
        # an explicitly active Matplotlib pan/zoom tool retains its own input.
        if (event.type() == QEvent.Type.Wheel and hasattr(self, "hop_scroll") and
                watched is self.connection_plots["hop_comparison"].canvas and
                not self.connection_plots["hop_comparison"].toolbar.mode):
            bar = self.hop_scroll.verticalScrollBar()
            if bar.maximum() > 0:
                delta = event.pixelDelta().y() or event.angleDelta().y() / 2
                bar.setValue(bar.value() - int(delta))
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def set_dataset(self, dataset: SpatialDataset, *, bind_children=True) -> None:
        """Replace data and invalidate cached results from the preceding dataset."""

        reset_result_display(self)

        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._dataset_generation += 1
        self.dataset = dataset
        if bind_children:
            self.grid_panel.set_dataset(dataset)
        self.result = None
        self.correlation_matrix = None
        self._invalidate_connections()
        for widget in (
            self.nearest_plot, self.neighbor_count_plot, self.spatial_plot,
            self.correlation_scatter, self.correlation_heatmap,
        ):
            widget.canvas.figure.clear()
            widget.toolbar.update()
            widget.canvas.draw_idle()
            widget.open_figure_button.set_figure_available(False)
        self.overview.setText("Run the analysis to view results.")
        self.progress.setValue(0)
        populate_samples(self.samples, dataset)
        populate_phenotype_sources(self.phenotype_source, dataset)
        self._refresh_populations()
        if self.hop_native:
            self.common_parameters.setVisible(self.samples.count() > 1 or self.phenotype_source.count() > 1)
        unit = coordinate_unit_label(dataset.coordinate_unit)
        self.radius.setSuffix(f" {unit}")
        self.grid_spacing.setSuffix(f" {unit}")
        self.graph_min.setSuffix(f" {unit}")
        self.graph_max.setToolTip(f"Inclusive maximum in {unit}; empty means no upper limit.")
        self.table_model.set_frame(pd.DataFrame())
        self.export_button.setEnabled(False)
        self._set_busy(False)
        self.status.setText("Choose populations A and B, radius, and dimensions; then click Run.")

    def _refresh_populations(self) -> None:
        if self.dataset is None:
            return
        column = str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() is not None else None
        populate_population_combo(self.population_a, self.dataset, column, include_all=False)
        populate_population_combo(self.population_b, self.dataset, column, include_all=False)
        if self.population_b.count() > 1 and self.population_b.currentIndex() == self.population_a.currentIndex():
            self.population_b.setCurrentIndex(1)
        populate_population_list(self.matrix_populations, self.dataset, column)
        values = set(population_values(self.dataset.frame, column)) if column else set()
        for widget in (self.participating_types, self.center_types):
            widget.blockSignals(True)
            populate_population_list(widget, self.dataset, column, checked_values=values)
            widget.blockSignals(False)
        if self.hop_native:
            self.excluded_types.blockSignals(True)
            populate_population_list(self.excluded_types, self.dataset, column, checked_values=set())
            self.excluded_types.blockSignals(False)
        self.hop_center.blockSignals(True)
        self.hop_center.clear()
        self.hop_center.addItem("All center types (separate matrices)", None)
        for value in sorted(values, key=str):
            self.hop_center.addItem(str(value), str(value))
        self.hop_center.blockSignals(False)
        self._invalidate_connections()

    def run(self) -> None:
        """Compute directional metrics, grid Pearson correlation, and optional matrix off-thread."""

        if self.dataset is None:
            return
        if self.analysis_mode.currentData() == "grid":
            self.grid_panel.run()
            return
        if self.analysis_mode.currentData() == "graph":
            self._run_connections()
            return
        samples = selected_samples(self.samples)
        if not samples:
            self.status.setText("Select at least one sample.")
            return
        if self.population_a.currentIndex() < 0 or self.population_b.currentIndex() < 0:
            self.status.setText("Population A and Population B must both contain cells.")
            return
        column = str(self.phenotype_source.currentData()) if self.phenotype_source.currentData() is not None else None
        population_a = selected_population(column, self.population_a)
        population_b = selected_population(column, self.population_b)
        matrix_populations = list(selected_populations(self.matrix_populations, column))
        for population in (population_a, population_b):
            if population not in matrix_populations:
                matrix_populations.append(population)
        config = ColocalizationConfig(
            population_a,
            population_b,
            radius=self.radius.value(),
            sample_ids=samples,
            dimensions=str(self.dimensions.currentData()),
            grid_spacing=self.grid_spacing.value(),
        )
        dataset = self.dataset
        generation = self._dataset_generation

        def work(cancel: Event, progress: Callable[[int, str], None]) -> object:
            result = run_colocalization(dataset, config, cancel_event=cancel, progress=progress)
            if cancel.is_set():
                return generation, None, None, None
            progress(96, "Building population correlation matrix")
            if {population.label for population in matrix_populations} == {
                config.population_a.label,
                config.population_b.label,
            }:
                count_columns = {
                    config.population_a.label: str(result.parameters["population_a_grid_count_column"]),
                    config.population_b.label: str(result.parameters["population_b_grid_count_column"]),
                }
                matrix_table = result.grid_neighborhoods
            else:
                neighborhoods = run_neighborhood(
                    dataset,
                    NeighborhoodConfig(
                        center_mode="grid",
                        populations=tuple(matrix_populations),
                        radius=config.radius,
                        sample_ids=config.sample_ids,
                        dimensions=config.dimensions,
                        grid_spacing=config.grid_spacing,
                    ),
                    cancel_event=cancel,
                )
                count_columns = {
                    label: columns["count"] for label, columns in neighborhoods.population_columns.items()
                }
                matrix_table = neighborhoods.table
            matrix = compute_population_correlation_matrix(
                matrix_table,
                count_columns,
                parameters={
                    "sample_ids": samples,
                    "coordinate_dimensions": config.dimensions,
                    "coordinate_unit": dataset.coordinate_unit,
                    "radius": config.radius,
                    "grid_spacing": config.grid_spacing,
                },
            )
            nearest_figure = build_directional_histograms(
                result.nearest_a_to_b,
                result.nearest_b_to_a,
                label_a=config.population_a.label,
                label_b=config.population_b.label,
                value_column="nearest_distance",
                x_label=f"Nearest distance ({coordinate_unit_label(dataset.coordinate_unit)})",
            )
            count_figure = build_directional_histograms(
                result.neighbors_a_to_b,
                result.neighbors_b_to_a,
                label_a=config.population_a.label,
                label_b=config.population_b.label,
                value_column="neighbor_count",
                x_label="Neighbor count",
            )
            spatial_figure = build_two_population_map(
                result.nearest_a_to_b,
                result.nearest_b_to_a,
                label_a=config.population_a.label,
                label_b=config.population_b.label,
                coordinate_unit=dataset.coordinate_unit,
            )
            scatter_figure = build_correlation_scatter(
                result.grid_neighborhoods,
                a_count_column=str(result.parameters["population_a_grid_count_column"]),
                b_count_column=str(result.parameters["population_b_grid_count_column"]),
                label_a=config.population_a.label,
                label_b=config.population_b.label,
                pearson_r=result.correlation.coefficient,
                p_value=result.correlation.p_value,
            )
            matrix_figure = build_correlation_heatmap(matrix.correlations)
            progress(100, "Colocalization analysis complete")
            return generation, result, matrix, (nearest_figure, count_figure, spatial_figure, scatter_figure, matrix_figure)

        self._start_task(work)

    def _start_task(self, work: Callable[[Event, Callable[[int, str], None]], object]) -> None:
        self._set_busy(True)
        self.progress.setValue(0)
        generation = self._dataset_generation
        frozen_input = result_input_key(self)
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

    def _task_complete(self, value: object) -> None:
        if isinstance(value, dict):
            if value["generation"] != self._dataset_generation:
                return
            result = value["result"]
            self.connection_result = result
            for key, figure in value["figures"].items():
                if key == "hop_comparison":
                    self._set_hop_figure(figure)
                else:
                    self.connection_plots[key].set_figure(figure)
            self._refresh_connection_table()
            self.export_button.setEnabled(True)
            self.results_tabs.setCurrentIndex(self.connection_tab_indices[0])
            effective = result.graph.parameters["effective_k_by_sample"]
            self.status.setText(f"Connections complete: {len(result.graph.nodes):,} nodes / {len(result.graph.edges):,} edges. "
                f"Effective K: {effective or 'N/A (Delaunay)'}. " + " ".join(result.warnings))
            self.result_ready.emit(result)
            return
        generation, result, matrix, figures = value
        if generation != self._dataset_generation or result is None:
            return
        self.result = result
        self.correlation_matrix = matrix
        nearest, counts, spatial, scatter, heatmap = figures
        self.nearest_plot.set_figure(nearest)
        self._refresh_distance_display()
        self.neighbor_count_plot.set_figure(counts)
        self._refresh_neighbor_count_display()
        self.spatial_plot.set_figure(spatial)
        self.correlation_scatter.set_figure(scatter)
        self.correlation_heatmap.set_figure(heatmap)
        combined = pd.concat((result.neighbors_a_to_b, result.neighbors_b_to_a), ignore_index=True)
        self.table_model.set_frame(combined)
        row = result.overview.iloc[0]
        r_value = row["neighborhood_pearson_r"]
        r_text = "NaN" if not np.isfinite(r_value) else f"{float(r_value):.4g}"
        warning_text = "<br>".join(result.warnings) if result.warnings else "None"
        self.overview.setText(
            f"<b>Population A:</b> {row['population_a']} ({int(row['n_a_cells']):,} cells)<br>"
            f"<b>Population B:</b> {row['population_b']} ({int(row['n_b_cells']):,} cells)<br>"
            f"<b>Radius:</b> {row['radius']} {coordinate_unit_label(str(result.parameters['coordinate_unit']))}<br>"
            f"<b>A → B median nearest distance:</b> {row['median_a_to_b_nearest_distance']:.4g}<br>"
            f"<b>B → A median nearest distance:</b> {row['median_b_to_a_nearest_distance']:.4g}<br>"
            f"<b>A with B neighbor:</b> {100 * row['fraction_a_with_b_neighbor']:.2f}% | "
            f"<b>B with A neighbor:</b> {100 * row['fraction_b_with_a_neighbor']:.2f}%<br>"
            f"<b>Mean B around A:</b> {row['mean_b_neighbors_around_a']:.4g} | "
            f"<b>Mean A around B:</b> {row['mean_a_neighbors_around_b']:.4g}<br>"
            f"<b>Neighborhood Pearson r:</b> {r_text} (N={int(row['n_grid_neighborhoods']):,})<br>"
            f"<b>Warnings:</b> {warning_text}<br>"
            "These metrics describe different spatial-association properties. They do not establish direct contact or biological causality."
        )
        self.results_tabs.setCurrentIndex(0)
        self.export_button.setEnabled(True)
        self.status.setText("Colocalization complete; directional metrics remain separate.")
        self.result_ready.emit(result)

    def _task_error(self, message: str, traceback: str) -> None:
        LOGGER.error("Colocalization analysis failed: %s\n%s", message, traceback)
        self.status.setText(f"Colocalization analysis failed: {message}")

    def _refresh_distance_display(self) -> None:
        """Rebuild only the histogram display, preserving all measured distances."""
        if self.result is None:
            return
        result = self.result
        log_x = self.log_distance_axis.isChecked()
        figure = build_directional_histograms(
            result.nearest_a_to_b, result.nearest_b_to_a,
            label_a=str(result.parameters["population_a"]), label_b=str(result.parameters["population_b"]),
            value_column="nearest_distance",
            x_label=f"Nearest distance ({coordinate_unit_label(str(result.parameters['coordinate_unit']))})",
            log_x=log_x,
        )
        self.nearest_plot.set_figure(figure)
        result.parameters["distance_display_xscale"] = "log" if log_x else "linear"
        result.parameters["log_display_nonpositive_policy"] = "omit from plot and annotate count; raw values retained"

    def _refresh_neighbor_count_display(self) -> None:
        """Rebuild count histograms with an optional zero-preserving log-like axis."""
        if self.result is None:
            return
        result = self.result
        log_x = self.log_neighbor_count_axis.isChecked()
        label_a = str(result.parameters["population_a"])
        label_b = str(result.parameters["population_b"])
        figure = build_directional_histograms(
            result.neighbors_a_to_b,
            result.neighbors_b_to_a,
            label_a=label_a,
            label_b=label_b,
            value_column="neighbor_count",
            x_label="Neighbor count",
            log_x=log_x,
            preserve_zero_on_log=True,
            discrete_integer=True,
        )
        self.neighbor_count_plot.set_figure(figure)
        result.parameters["neighbor_count_display_xscale"] = "symlog_zero_preserving" if log_x else "linear"
        result.parameters["neighbor_count_zero_policy"] = "retain zero-neighbor cells in the displayed histogram"
        result.parameters["neighbor_count_histogram_bins"] = "integer-centered contiguous bins"

    def _task_progress(self, percent: int, message: str) -> None:
        self.progress.setValue(percent)
        self.status.setText(message)

    def _task_finished(self) -> None:
        self._set_busy(False)
        self.task = None

    def _set_busy(self, busy: bool) -> None:
        self.run_button.setEnabled(not busy and self.dataset is not None)
        self.cancel_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and self._has_active_result())
        self.common_parameters.setEnabled(not busy)
        self.legacy_parameters.setEnabled(not busy)
        self.connection_parameters.setEnabled(not busy)

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested; current cKDTree work will finish safely.")

    def export_results(self) -> None:
        """Open the shared selective Export Results dialog."""

        if self.analysis_mode.currentData() == "grid":
            self.grid_panel.export_results()
            return
        if self.analysis_mode.currentData() == "graph":
            result = self.connection_result
            if result is None:
                return
            if not validate_result_input(self):
                return
            figures = build_cell_connection_figures(result)
            section = getattr(self, "export_section", None)
            if section is not None:
                figures = {key: figure for key, figure in figures.items()
                           if (key == "hop_comparison") == (section == "hop")}
            artifacts = cell_connection_export_artifacts(result, figures)
            default_folder = Path(self.dataset.source_path).parent / "exports" if self.dataset else Path.cwd() / "exports"
            self.export_coordinator.open(artifacts, default_prefix=timestamped_stem("selected_samples", "cell_connections"),
                                         default_folder=default_folder)
            return
        if self.result is None or self.correlation_matrix is None:
            return
        result = self.result
        matrix = self.correlation_matrix
        sample_label = "+".join(str(value) for value in result.parameters.get("sample_ids", [])) or "selected_samples"
        label_a = str(result.parameters["population_a"])
        label_b = str(result.parameters["population_b"])
        figures = {
            "nearest_distance": build_directional_histograms(
                result.nearest_a_to_b,
                result.nearest_b_to_a,
                label_a=label_a,
                label_b=label_b,
                value_column="nearest_distance",
                x_label=f"Nearest distance ({coordinate_unit_label(str(result.parameters['coordinate_unit']))})",
                log_x=self.log_distance_axis.isChecked(),
            ),
            "neighbor_counts": build_directional_histograms(
                result.neighbors_a_to_b,
                result.neighbors_b_to_a,
                label_a=label_a,
                label_b=label_b,
                value_column="neighbor_count",
                x_label="Neighbor count",
                log_x=self.log_neighbor_count_axis.isChecked(),
                preserve_zero_on_log=True,
                discrete_integer=True,
            ),
            "spatial_map": build_two_population_map(
                result.nearest_a_to_b,
                result.nearest_b_to_a,
                label_a=label_a,
                label_b=label_b,
                coordinate_unit=str(result.parameters["coordinate_unit"]),
            ),
            "correlation_matrix": build_correlation_heatmap(matrix.correlations),
            "correlation_scatter": build_correlation_scatter(
                result.grid_neighborhoods,
                a_count_column=str(result.parameters["population_a_grid_count_column"]),
                b_count_column=str(result.parameters["population_b_grid_count_column"]),
                label_a=label_a,
                label_b=label_b,
                pearson_r=result.correlation.coefficient,
                p_value=result.correlation.p_value,
            ),
        }
        artifacts = colocalization_export_artifacts(
            result,
            correlation_matrix=matrix,
            figures=figures,
        )
        default_folder = Path(self.dataset.source_path).parent / "exports" if self.dataset else Path.cwd() / "exports"
        self.export_coordinator.open(
            artifacts,
            default_prefix=timestamped_stem(sample_label, "colocalization"),
            default_folder=default_folder,
        )

    def _refresh_visible_plot(self, _index: int) -> None:
        for widget in (
            self.nearest_plot,
            self.neighbor_count_plot,
            self.spatial_plot,
            self.correlation_scatter,
            self.correlation_heatmap,
            *self.connection_plots.values(),
        ):
            if widget.isVisible():
                widget.schedule_refresh()
