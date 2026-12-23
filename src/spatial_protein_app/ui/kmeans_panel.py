"""K-means analysis panel with compact controls and tabbed results."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.analysis.clustering import KMeansConfig, KMeansResult, run_kmeans
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.services.export_artifact_providers import kmeans_export_artifacts
from spatial_protein_app.services.export_service import timestamped_stem
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.figure_viewer import OpenFigureButton, toolbar_with_open_button
from spatial_protein_app.visualization.cluster_plots import (
    build_cluster_feature_heatmap,
    build_cluster_scatter,
)

LOGGER = logging.getLogger("spatial_protein_app.ui.kmeans")


class KMeansPanel(QWidget):
    """Run K-means without blocking the GUI and show results in separate tabs."""

    OVERVIEW_TAB = 0
    TABLE_TAB = 1
    SPATIAL_TAB = 2
    HEATMAP_TAB = 3

    def __init__(self, task_runner: TaskRunner, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.dataset: SpatialDataset | None = None
        self.result: KMeansResult | None = None
        self.cluster_figure: Figure | None = None
        self.feature_figure: Figure | None = None
        self.task: CancellableTask | None = None
        self._dataset_generation = 0

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(5)

        self.main_splitter = QSplitter(Qt.Vertical)
        self.main_splitter.setChildrenCollapsible(False)
        root.addWidget(self.main_splitter, 1)

        settings = self._build_settings_widget()
        self.results_tabs = self._build_results_tabs()
        self.main_splitter.addWidget(settings)
        self.main_splitter.addWidget(self.results_tabs)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([285, 520])

        self._canvas_refresh_timer = QTimer(self)
        self._canvas_refresh_timer.setSingleShot(True)
        self._canvas_refresh_timer.setInterval(100)
        self._canvas_refresh_timer.timeout.connect(self._refresh_visible_canvas)
        self.results_tabs.currentChanged.connect(self._on_results_tab_changed)

    def _build_settings_widget(self) -> QWidget:
        widget = QWidget(self)
        widget.setMinimumHeight(220)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        selector_row = QHBoxLayout()
        selector_row.setSpacing(8)
        feature_group = QGroupBox("Marker expression (checked = included)")
        feature_layout = QVBoxLayout(feature_group)
        feature_layout.setContentsMargins(6, 5, 6, 5)
        self.features = QListWidget()
        self.features.setMinimumHeight(105)
        self.features.setMaximumHeight(155)
        self.features.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        feature_layout.addWidget(self.features)
        selector_row.addWidget(feature_group, 3)

        coordinate_group = QGroupBox("Spatial information (optional)")
        coordinate_layout = QVBoxLayout(coordinate_group)
        coordinate_layout.setContentsMargins(6, 5, 6, 5)
        self.coordinates = QListWidget()
        self.coordinates.setMinimumHeight(75)
        self.coordinates.setMaximumHeight(105)
        self.coordinates.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        coordinate_layout.addWidget(self.coordinates)
        selector_row.addWidget(coordinate_group, 1)

        sample_group = QGroupBox("Samples (checked = included)")
        sample_layout = QVBoxLayout(sample_group)
        sample_layout.setContentsMargins(6, 5, 6, 5)
        self.samples = QListWidget()
        self.samples.setMinimumHeight(75)
        self.samples.setMaximumHeight(105)
        self.samples.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        sample_layout.addWidget(self.samples)
        selector_row.addWidget(sample_group, 2)
        layout.addLayout(selector_row)

        parameters = QGridLayout()
        parameters.setHorizontalSpacing(7)
        parameters.setVerticalSpacing(3)
        self.k_spin = QSpinBox()
        self.k_spin.setRange(2, 999)
        self.k_spin.setValue(6)
        self.k_mode = QComboBox()
        self.k_mode.addItem("Auto (Davies–Bouldin)", "auto")
        self.k_mode.addItem("Manual", "manual")
        self.k_spin.setEnabled(False)
        self.k_mode.currentIndexChanged.connect(lambda: self.k_spin.setEnabled(self.k_mode.currentData() == "manual"))
        self.coordinate_weight = QDoubleSpinBox()
        self.coordinate_weight.setRange(0.0, 1000.0)
        self.coordinate_weight.setDecimals(2)
        self.coordinate_weight.setValue(0.0)
        self.expression_weight = QDoubleSpinBox()
        self.expression_weight.setRange(0.0, 1000.0)
        self.expression_weight.setDecimals(2)
        self.expression_weight.setValue(1.0)
        self.normalization = QComboBox()
        self.normalization.addItem("Standardize: subtract mean / standard deviation", "standardize")
        self.normalization.addItem("Raw MFI per cell", "raw")
        self.normalization.addItem("Normalize to maximum", "max")
        self.normalization.addItem("Normalize to mean", "mean")
        self.normalization.addItem("Binary: value > 1", "binary")
        self.normalization_scope = QComboBox()
        self.normalization_scope.addItem("Sample", "sample")
        self.normalization_scope.addItem("Dataset", "dataset")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setValue(42)
        controls: list[tuple[str, QWidget]] = [
            ("K selection", self.k_mode),
            ("K", self.k_spin),
            ("Spatial coordinate weight", self.coordinate_weight),
            ("Expression/intensity weight", self.expression_weight),
            ("Normalization", self.normalization),
            ("Normalize per", self.normalization_scope),
            ("Random seed", self.seed_spin),
        ]
        for index, (label, control) in enumerate(controls):
            row = index // 4
            column = (index % 4) * 2
            parameters.addWidget(QLabel(label), row, column)
            parameters.addWidget(control, row, column + 1)
            parameters.setColumnStretch(column + 1, 1)
        layout.addLayout(parameters)
        actions = QHBoxLayout()
        self.run_button = QPushButton("Run K-means")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.export_button = QPushButton("Export...")
        self.export_button.setEnabled(False)
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export_results)
        for button in (self.run_button, self.cancel_button, self.export_button):
            actions.addWidget(button)
        layout.addLayout(actions)

        self.status = QLabel("Import data to configure K-means.")
        self.export_coordinator = ExportCoordinator(self.task_runner, self)
        self.export_coordinator.status_changed.connect(self.status.setText)
        self.export_coordinator.busy_changed.connect(
            lambda busy: self.export_button.setEnabled(not busy and self.result is not None)
        )
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.status.setStyleSheet(
            "QLabel { background: palette(alternate-base); padding: 5px; border: 1px solid palette(mid); border-radius: 3px; }"
        )
        layout.addWidget(self.status)
        return widget

    def _build_results_tabs(self) -> QTabWidget:
        tabs = QTabWidget(self)
        tabs.setDocumentMode(True)
        tabs.setMinimumHeight(250)
        tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        overview_page = QWidget()
        overview_layout = QVBoxLayout(overview_page)
        overview_layout.setContentsMargins(6, 6, 6, 6)
        self.overview_text = QLabel("Run K-means to view analysis details.")
        self.overview_text.setWordWrap(True)
        self.overview_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        overview_layout.addWidget(self.overview_text)
        self.overview_table = self._new_table()
        overview_layout.addWidget(self.overview_table, 1)
        tabs.addTab(overview_page, "Overview")

        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.setContentsMargins(6, 6, 6, 6)
        rename_row = QHBoxLayout()
        rename_row.addWidget(QLabel("Cluster number"))
        self.rename_cluster = QSpinBox()
        self.rename_cluster.setRange(1, 1)
        rename_row.addWidget(self.rename_cluster)
        rename_row.addWidget(QLabel("Display name"))
        self.rename_text = QLineEdit()
        self.rename_text.setPlaceholderText("Optional researcher annotation")
        rename_row.addWidget(self.rename_text, 1)
        self.rename_button = QPushButton("Rename cluster")
        self.rename_button.clicked.connect(self.rename_selected_cluster)
        rename_row.addWidget(self.rename_button)
        table_layout.addLayout(rename_row)
        self.summary_table = self._new_table()
        table_layout.addWidget(self.summary_table, 1)
        tabs.addTab(table_page, "Cluster table")

        spatial_page = QWidget()
        spatial_page.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        spatial_layout = QVBoxLayout(spatial_page)
        spatial_layout.setContentsMargins(3, 3, 3, 3)
        self.cluster_canvas = FigureCanvasQTAgg(Figure(figsize=(8, 5)))
        self.cluster_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.cluster_toolbar = NavigationToolbar2QT(self.cluster_canvas, spatial_page)
        self.cluster_open_figure_button = OpenFigureButton(self.cluster_canvas, spatial_page)
        spatial_layout.addWidget(
            toolbar_with_open_button(self.cluster_toolbar, self.cluster_open_figure_button, spatial_page)
        )
        spatial_layout.addWidget(self.cluster_canvas, 1)
        spatial_layout.setStretch(0, 0)
        spatial_layout.setStretch(1, 1)
        tabs.addTab(spatial_page, "Spatial plot")

        heatmap_page = QWidget()
        heatmap_page.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        heatmap_layout = QVBoxLayout(heatmap_page)
        heatmap_layout.setContentsMargins(3, 3, 3, 3)
        self.feature_canvas = FigureCanvasQTAgg(Figure(figsize=(8, 5)))
        self.feature_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.feature_toolbar = NavigationToolbar2QT(self.feature_canvas, heatmap_page)
        self.feature_open_figure_button = OpenFigureButton(self.feature_canvas, heatmap_page)
        heatmap_layout.addWidget(
            toolbar_with_open_button(self.feature_toolbar, self.feature_open_figure_button, heatmap_page)
        )
        heatmap_layout.addWidget(self.feature_canvas, 1)
        heatmap_layout.setStretch(0, 0)
        heatmap_layout.setStretch(1, 1)
        tabs.addTab(heatmap_page, "Feature heatmap")

        return tabs

    @staticmethod
    def _new_table() -> QTableWidget:
        table = QTableWidget()
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        table.setAlternatingRowColors(True)
        table.setSortingEnabled(True)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        table.verticalHeader().setVisible(False)
        return table

    def set_dataset(self, dataset: SpatialDataset) -> None:
        """Populate samples and selectable features for a dataset."""
        if self.task is not None:
            self.task.cancel()
        self.task = None
        self._dataset_generation += 1
        self.dataset = dataset
        self.result = None
        self.cluster_figure = None
        self.feature_figure = None
        for canvas, toolbar in (
            (self.cluster_canvas, self.cluster_toolbar),
            (self.feature_canvas, self.feature_toolbar),
        ):
            canvas.figure.clear()
            toolbar.update()
            canvas.draw_idle()
        self.cluster_open_figure_button.set_figure_available(False)
        self.feature_open_figure_button.set_figure_available(False)
        self.export_button.setEnabled(False)
        self._set_running(False)
        self.features.clear()
        self.coordinates.clear()
        self.samples.clear()
        expression_by_column = {column: marker for marker, column in dataset.expression_columns.items()}
        coordinate_columns = [
            dataset.field_mapping[role]
            for role in ("x", "y", "z")
            if role in dataset.field_mapping and dataset.field_mapping[role] in dataset.frame.columns
        ]
        for column, marker in expression_by_column.items():
            if column in coordinate_columns:
                continue
            item = QListWidgetItem(f"{marker}: {column}")
            item.setData(Qt.UserRole, column)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.features.addItem(item)
        for column in coordinate_columns:
            item = QListWidgetItem(column)
            item.setData(Qt.UserRole, column)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.coordinates.addItem(item)
        sample_column = dataset.field_mapping.get("sample_id")
        if sample_column and sample_column in dataset.frame.columns:
            sample_values = dataset.frame[sample_column].astype("string").dropna().unique()
            for sample in sample_values:
                item = QListWidgetItem(str(sample))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                self.samples.addItem(item)
        self.status.setText(f"Ready: {len(dataset.frame):,} rows, {len(dataset.expression_columns)} expression candidates.")
        self.overview_text.setText("Run K-means to view analysis details.")
        for table in (self.overview_table, self.summary_table):
            self._clear_table(table)

    def _selected_features(self) -> list[str]:
        return [
            str(self.features.item(index).data(Qt.UserRole))
            for index in range(self.features.count())
            if self.features.item(index).checkState() == Qt.Checked
        ]

    def _selected_coordinates(self) -> tuple[str, ...]:
        return tuple(
            str(self.coordinates.item(index).data(Qt.UserRole))
            for index in range(self.coordinates.count())
            if self.coordinates.item(index).checkState() == Qt.Checked
        )

    def _selected_samples(self) -> list[str] | None:
        if self.samples.count() == 0:
            return None
        selected = [
            self.samples.item(index).text() for index in range(self.samples.count()) if self.samples.item(index).checkState() == Qt.Checked
        ]
        if not selected:
            raise ValueError("Select at least one sample.")
        return selected

    def _config(self) -> KMeansConfig:
        if self.dataset is None:
            raise ValueError("Import data before running K-means.")
        return KMeansConfig(
            feature_columns=self._selected_features(),
            n_clusters=self.k_spin.value(),
            auto_select_k=self.k_mode.currentData() == "auto",
            coordinate_columns=self._selected_coordinates(),
            coordinate_weight=self.coordinate_weight.value(),
            expression_weight=self.expression_weight.value(),
            normalization=str(self.normalization.currentData()),
            normalization_scope=str(self.normalization_scope.currentData()),
            normalization_sample_column=self.dataset.field_mapping.get("sample_id"),
            random_state=self.seed_spin.value(),
        )

    def run(self) -> None:
        """Run clustering in a worker and refresh all result tabs on completion."""
        if self.dataset is None:
            QMessageBox.warning(self, "K-means", "Import data first.")
            return
        try:
            config = self._config()
            samples = self._selected_samples()
        except ValueError as exc:
            QMessageBox.warning(self, "K-means", str(exc))
            return
        dataset = self.dataset
        generation = self._dataset_generation
        self._set_running(True)
        self.status.setText("Running K-means in the background…")

        def work(cancel: Event, progress: Callable[[int, str], None]) -> tuple:
            progress(10, "Preparing features")
            if cancel.is_set():
                return None, None, None
            result = run_kmeans(dataset, config, sample_ids=samples, cancel_event=cancel, progress=progress)
            progress(75, "Building result figures")
            cluster_figure = build_cluster_scatter(
                result.labeled_frame,
                x_column=dataset.field_mapping["x"],
                y_column=dataset.field_mapping["y"],
                cluster_column=result.result_column,
                coordinate_unit=dataset.coordinate_unit,
            )
            feature_figure = build_cluster_feature_heatmap(result.summary.feature_matrix)
            progress(100, "Complete")
            return result, cluster_figure, feature_figure

        task = self.task_runner.submit(work)
        self.task = task

        def is_current() -> bool:
            return generation == self._dataset_generation and self.task is task

        task.signals.result.connect(lambda value: self._complete(value) if is_current() else None)
        task.signals.error.connect(lambda message, traceback: self._error(message, traceback) if is_current() else None)
        task.signals.progress.connect(
            lambda value, message: self.status.setText(f"{message} ({value}%)") if is_current() else None
        )
        task.signals.cancelled.connect(lambda: self._cancelled() if is_current() else None)
        task.signals.finished.connect(lambda: self._finished() if is_current() else None)

    def _finished(self) -> None:
        self.task = None
        self._set_running(False)

    def _complete(self, value: object) -> None:
        result, cluster_figure, feature_figure = value  # type: ignore[misc]
        self.result = result
        self.cluster_figure = cluster_figure
        self.feature_figure = feature_figure
        self._set_canvas_figure(self.cluster_canvas, cluster_figure, self.cluster_toolbar)
        self._set_canvas_figure(self.feature_canvas, feature_figure, self.feature_toolbar)
        self._refresh_summary_views()
        cluster_count = int(result.parameters["cluster_count"])
        self.k_spin.setValue(cluster_count)
        self.rename_cluster.setRange(1, max(1, cluster_count))
        self._set_running(False)
        self.export_button.setEnabled(True)
        valid_rows = int(result.parameters.get("valid_rows", len(result.labels)))
        dropped_rows = int(result.parameters.get("dropped_rows", 0))
        inertia = float(result.parameters["inertia"])
        self.status.setText(
            f"K-means complete: {valid_rows:,} valid rows, {dropped_rows:,} excluded, "
            f"K={cluster_count} ({result.parameters['k_selection_mode']}), inertia={inertia:.4g}."
        )
        self.results_tabs.setCurrentIndex(self.OVERVIEW_TAB)

    def _error(self, message: str, traceback_text: str = "") -> None:
        self._set_running(False)
        self.status.setText(f"Task failed: {message}")
        QMessageBox.critical(self, "K-means task failed", message)

    def _cancelled(self) -> None:
        self._set_running(False)
        self.status.setText("Task cancelled. Previous completed results remain available.")

    def _set_running(self, running: bool) -> None:
        self.run_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.export_button.setEnabled(not running and self.result is not None)

    def cancel(self) -> None:
        """Request cooperative cancellation of the active K-means task."""
        if self.task is not None:
            self.task.cancel()
            self.status.setText("Cancellation requested…")
        self.cancel_button.setEnabled(False)

    def _cluster_display_names(self) -> dict[int, str]:
        if self.result is None:
            return {}
        raw = self.result.parameters.get("cluster_display_names", {})
        if not isinstance(raw, dict):
            return {}
        return {int(key): str(value) for key, value in raw.items() if str(value).strip()}

    def _summary_for_display(self) -> pd.DataFrame:
        if self.result is None:
            return pd.DataFrame()
        summary = self.result.summary.summary.copy()
        names = self._cluster_display_names()
        summary.insert(1, "display_name", [names.get(int(cluster), f"Cluster {int(cluster)}") for cluster in summary["cluster"]])
        return summary

    def _refresh_summary_views(self) -> None:
        if self.result is None:
            return
        summary = self._summary_for_display()
        self._fill_table(self.summary_table, summary)
        self._fill_table(self.overview_table, summary.loc[:, ["cluster", "display_name", "count", "percentage"]])
        parameters = self.result.parameters
        samples = parameters.get("sample_ids") or ["all loaded samples"]
        sample_count = len(samples) if isinstance(samples, list) else 1
        normalization = str(parameters.get("normalization", "subtract_mean"))
        self.overview_text.setText(
            " | ".join(
                [
                    f"Selected K: {int(parameters['cluster_count'])}",
                    "Selection method: " + (
                        "Davies–Bouldin automatic" if parameters.get("k_selection_mode") == "davies_bouldin_automatic" else "Manual"
                    ),
                    f"valid rows: {int(parameters.get('valid_rows', len(self.result.labels))):,}",
                    f"samples: {sample_count}",
                    f"features: {len(parameters.get('feature_columns', []))}",
                    f"normalization: {normalization}",
                    f"spatial weight: {float(parameters['coordinate_weight']):g}",
                    f"expression weight: {float(parameters['expression_weight']):g}",
                    f"normalize per: {parameters.get('normalization_scope_effective', 'dataset')}",
                    f"random seed: {int(parameters['random_state'])}",
                    f"inertia: {float(parameters['inertia']):.4g}",
                ]
            )
        )

    def _fill_table(self, table: QTableWidget, frame: pd.DataFrame) -> None:
        table.setSortingEnabled(False)
        table.clear()
        table.setRowCount(len(frame))
        table.setColumnCount(len(frame.columns))
        table.setHorizontalHeaderLabels([str(column) for column in frame.columns])
        for row_index, row in enumerate(frame.itertuples(index=False, name=None)):
            for column_index, value in enumerate(row):
                table.setItem(row_index, column_index, QTableWidgetItem(self._format_value(value)))
        header = table.horizontalHeader()
        for column_index in range(len(frame.columns)):
            if column_index < 4:
                header.setSectionResizeMode(column_index, QHeaderView.ResizeToContents)
            else:
                header.setSectionResizeMode(column_index, QHeaderView.Interactive)
                table.setColumnWidth(column_index, 155)
        header.setStretchLastSection(False)
        table.setSortingEnabled(True)

    @staticmethod
    def _format_value(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.4g}"
        return str(value)

    @staticmethod
    def _clear_table(table: QTableWidget) -> None:
        table.clear()
        table.setRowCount(0)
        table.setColumnCount(0)

    def _set_canvas_figure(
        self,
        canvas: FigureCanvasQTAgg,
        figure: Figure,
        toolbar: NavigationToolbar2QT,
    ) -> None:
        """Attach a new figure and defer its first layout until Qt geometry is final."""
        canvas.figure = figure
        figure.set_canvas(canvas)
        toolbar.update()
        if canvas is self.cluster_canvas:
            self.cluster_open_figure_button.set_figure_available(True)
        elif canvas is self.feature_canvas:
            self.feature_open_figure_button.set_figure_available(True)
        canvas.updateGeometry()
        self._schedule_visible_canvas_refresh(0)

    def _on_results_tab_changed(self, _index: int) -> None:
        """Refresh a plot after its previously hidden tab has completed layout."""
        self._schedule_visible_canvas_refresh(0)
        self._schedule_visible_canvas_refresh(80)

    def _schedule_visible_canvas_refresh(self, delay_ms: int = 100) -> None:
        """Queue a lightweight redraw without rerunning any analysis."""
        if delay_ms <= 0:
            QTimer.singleShot(0, self._refresh_visible_canvas)
        else:
            self._canvas_refresh_timer.start(delay_ms)

    def _visible_canvas(self) -> FigureCanvasQTAgg | None:
        """Return the Matplotlib canvas on the currently selected result tab."""
        return {
            self.SPATIAL_TAB: self.cluster_canvas,
            self.HEATMAP_TAB: self.feature_canvas,
        }.get(self.results_tabs.currentIndex())

    def _refresh_visible_canvas(self) -> None:
        """Synchronize the visible Figure with its real Canvas size and redraw it."""
        canvas = self._visible_canvas()
        if canvas is None or not canvas.isVisible():
            return
        self._refresh_canvas_layout(canvas)

    def _refresh_canvas_layout(self, canvas: FigureCanvasQTAgg) -> None:
        """Repair a swapped Figure's size using the final Qt Canvas geometry."""
        canvas.updateGeometry()
        width = canvas.width()
        height = canvas.height()
        if width < 2 or height < 2:
            return

        figure = canvas.figure
        pixel_ratio = float(canvas.device_pixel_ratio)
        target_width = width * pixel_ratio
        target_height = height * pixel_ratio
        current_width, current_height = figure.get_size_inches() * figure.dpi
        if abs(current_width - target_width) > 1 or abs(current_height - target_height) > 1:
            figure.set_size_inches(
                target_width / figure.dpi,
                target_height / figure.dpi,
                forward=False,
            )
        LOGGER.debug(
            "K-means canvas layout: window=%sx%s tab=%sx%s canvas=%sx%s "
            "figure=%.1fx%.1f dpi=%.1f ratio=%.2f",
            self.window().width(),
            self.window().height(),
            self.results_tabs.width(),
            self.results_tabs.height(),
            width,
            height,
            figure.get_figwidth(),
            figure.get_figheight(),
            figure.dpi,
            pixel_ratio,
        )
        canvas.draw_idle()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Debounce display-only redraws while the user resizes the window."""
        super().resizeEvent(event)
        if hasattr(self, "_canvas_refresh_timer"):
            self._schedule_visible_canvas_refresh(100)

    def showEvent(self, event: QShowEvent) -> None:
        """Refresh the first visible plot after the initial Qt layout pass."""
        super().showEvent(event)
        if hasattr(self, "_canvas_refresh_timer"):
            self._schedule_visible_canvas_refresh(0)
            self._schedule_visible_canvas_refresh(80)

    def rename_selected_cluster(self) -> None:
        """Store a display name and refresh views without rerunning K-means."""
        if self.result is None:
            return
        cluster = self.rename_cluster.value()
        name = self.rename_text.text().strip()
        names = self.result.parameters.setdefault("cluster_display_names", {})
        if not isinstance(names, dict):
            names = {}
            self.result.parameters["cluster_display_names"] = names
        if name:
            names[str(cluster)] = name
        else:
            names.pop(str(cluster), None)
        self._refresh_summary_views()
        self._refresh_spatial_plot()
        self.status.setText(f"Cluster {cluster} display name updated. Original cluster number is preserved.")

    def _refresh_spatial_plot(self) -> None:
        if self.result is None or self.dataset is None:
            return
        self.cluster_figure = build_cluster_scatter(
            self.result.labeled_frame,
            x_column=self.dataset.field_mapping["x"],
            y_column=self.dataset.field_mapping["y"],
            cluster_column=self.result.result_column,
            cluster_names=self._cluster_display_names(),
            coordinate_unit=self.dataset.coordinate_unit,
        )
        self._set_canvas_figure(self.cluster_canvas, self.cluster_figure, self.cluster_toolbar)

    def export_results(self) -> None:
        """Open the shared selective Export Results dialog."""
        if self.result is None or self.dataset is None:
            QMessageBox.warning(self, "Export", "Run K-means first.")
            return
        sample_values = self.result.parameters.get("sample_ids") or ["all_samples"]
        artifacts = kmeans_export_artifacts(
            self.result,
            cluster_figure=self.cluster_figure,
            heatmap_figure=self.feature_figure,
        )
        self.export_coordinator.open(
            artifacts,
            default_prefix=timestamped_stem("-".join(sample_values), "kmeans"),
            default_folder=Path(self.dataset.source_path).parent / "exports",
        )
