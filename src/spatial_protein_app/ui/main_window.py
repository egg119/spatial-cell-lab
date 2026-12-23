"""Main research-use desktop window for import and Phase 1/2B workflows."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from threading import Event

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
)

from spatial_protein_app.io.tabular_importer import TabularDataImporter
from spatial_protein_app.models.import_config import ImportConfig
from spatial_protein_app.models.project_state import ProjectState
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.lifecycle import dispose_ui, retire_task
from spatial_protein_app.ui.trspa_workspace import TRSpaWorkspace
from spatial_protein_app.ui.widgets.dataframe_table import DataFrameTableModel
from spatial_protein_app.ui.widgets.spatial_controls import populate_population_list, selected_populations

LOGGER = logging.getLogger("spatial_protein_app.ui")


class MainWindow(QMainWindow):
    """Top-level UI that coordinates import state and Phase 1 analysis panels."""

    dataset_changed = Signal(object)
    cards_ready = Signal()

    def __init__(self, *, lazy=False) -> None:
        super().__init__()
        self.setWindowTitle("Spatial Protein & Cell Analysis — Research Use Only")
        self.setMinimumSize(1000, 700)
        self.resize(1280, 900)
        self.state = ProjectState()
        self.runner = TaskRunner(self)
        self._closing = False
        self.import_task: CancellableTask | None = None
        self.import_configuration: tuple[object, ImportConfig] | None = None
        self._scoped_dataset = None
        self._scope_unavailable = False
        self.lazy = lazy
        self._cards_ready = False
        self.data_table = QTableView() if lazy else QTableWidget()
        if lazy:
            self.preview_model = DataFrameTableModel()
            self.preview_model.setParent(self.data_table)
            self.data_table.setModel(self.preview_model)
        self.data_preview_summary = QLabel("Import a table to view its fields and first 500 rows.")
        self.data_preview_summary.setWordWrap(True)

        self.import_action = QAction("导入数据…", self)
        self.import_action.triggered.connect(self.open_import)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("For research use only. Not for clinical diagnosis.")
        self.workspace = TRSpaWorkspace(self)
        self.setCentralWidget(self.workspace)
        self.import_page = self.workspace.scrolls[0].body
        if not lazy:
            self.ensure_cards()

    def ensure_cards(self):
        if self._cards_ready or self._closing:
            return
        self.workspace._build_cards()
        self._cards_ready = True
        self._wire_cards()
        if self.lazy:
            self.workspace.queue_dataset(self.analysis_dataset)
        self.cards_ready.emit()

    def _wire_cards(self):
        from spatial_protein_app.ui.batch_analysis_panel import BatchAnalysisPanel

        self.heatmap_panel.result_ready.connect(lambda result: self._store_spatial_result("protein_expression", result))
        self.heatmap_panel.result_invalidated.connect(lambda: self.state.analysis_results.pop("protein_expression", None))
        self.spatial_analysis_panel.interaction_network_panel.set_source(self.kmeans_panel)
        self.kmeans_panel.result_ready.connect(lambda result: self._store_spatial_result("kmeans", result))
        self.kmeans_panel.display_changed.connect(lambda result: self._store_spatial_result("kmeans", result))
        self.kmeans_panel.result_invalidated.connect(self._invalidate_neighborhood_results)
        self.spatial_analysis_panel.result_ready.connect(self._store_spatial_result)
        self.spatial_analysis_panel.cell_density_panel.result_invalidated.connect(
            lambda: self.state.analysis_results.pop("cell_density", None))
        self.spatial_analysis_panel.colocalization_panel.result_invalidated.connect(
            lambda: self.state.analysis_results.pop("colocalization", None))
        self.spatial_analysis_panel.point_pattern_panel.result_invalidated.connect(
            lambda: self.state.analysis_results.pop("point_pattern", None))
        self.spatial_analysis_panel.nearest_panel.result_invalidated.connect(
            lambda: self.state.analysis_results.pop("nearest_neighbor", None))
        # The former tab owned this controller. Although its page is no longer
        # mounted, it must remain in the window's QObject destruction tree.
        self.batch_analysis_panel = BatchAnalysisPanel(self.runner, self, self)
        self.batch_analysis_panel.configure_requested.connect(self._open_module_parameters)
        self.batch_analysis_panel.running_changed.connect(self._batch_running_changed)
        self.batch_analysis_panel.hide()
        point = self.spatial_analysis_panel.point_pattern_panel
        grid = self.spatial_analysis_panel.colocalization_panel.grid_panel
        grid.result_ready.connect(lambda result: self._store_spatial_result("grid_cooccurrence", result))
        grid.result_invalidated.connect(lambda: self.state.analysis_results.pop("grid_cooccurrence", None))
        point.cpcf_panel.result_ready.connect(lambda result: self._store_spatial_result("cpcf", result))
        point.local_panel.result_ready.connect(lambda result: self._store_spatial_result("local_pair_mixing", result))
        point.cpcf_panel.result_invalidated.connect(lambda: self.state.analysis_results.pop("cpcf", None))
        point.local_panel.result_invalidated.connect(lambda: self.state.analysis_results.pop("local_pair_mixing", None))
        self.hop_panel.result_ready.connect(lambda result: self._store_spatial_result("hop", result))
        self.hop_panel.result_invalidated.connect(lambda: self.state.analysis_results.pop("hop", None))
        self.spatial_analysis_panel.tumor_boundary_panel.result_invalidated.connect(
            lambda: self.state.analysis_results.pop("tumor_immune_boundary", None))
        self.spatial_analysis_panel.spatial_colocalization_panel.result_invalidated.connect(
            lambda: self.state.analysis_results.pop("spatial_colocalization_index", None))
        self.spatial_analysis_panel.spatial_colocalization_panel.protein_panel.result_invalidated.connect(
            lambda: self.state.analysis_results.pop("protein_protein_neighborhood_coenrichment", None))
        self.spatial_analysis_panel.interaction_network_panel.result_invalidated.connect(
            lambda: self.state.analysis_results.pop("interaction_network", None))

    def open_import(self) -> None:
        """Open shared field mapping, then load the selected table in a worker thread."""

        if self._closing:
            return
        from spatial_protein_app.ui.import_wizard import ImportWizard

        wizard = ImportWizard(self)
        if not wizard.exec():
            return
        try:
            config = wizard.selected_config()
        except ValueError as error:
            QMessageBox.warning(self, "Incomplete import mapping", str(error))
            return
        source_format = config.source_format or config.path.suffix.lstrip(".").upper()
        self.statusBar().showMessage(f"Importing {source_format} table…")

        def work(_cancel: Event, progress: Callable[[int, str], None]) -> object:
            progress(10, f"Reading {source_format} table")
            dataset = TabularDataImporter().load(config)
            progress(100, "Import complete")
            return dataset

        self.import_task = self.runner.submit(work)
        self.import_task.signals.result.connect(lambda result: self.accept_table_import(result, config))
        self.import_task.signals.error.connect(self._import_error)
        self.import_task.signals.progress.connect(self._import_progress)

    def _import_progress(self, _value, message) -> None:
        if not self._closing:
            self.statusBar().showMessage(message)

    def accept_table_import(self, dataset: object, config: ImportConfig, *, warn_regions: bool = True) -> None:
        if not self._closing:
            self.import_configuration = dataset, config
            self._import_complete(dataset, warn_regions=warn_regions)

    def closeEvent(self, event) -> None:
        # Presentation filters and redraw timers must not run during QObject
        # tree destruction. Frozen workers are cancelled, not repurposed.
        if not self._closing:
            self._closing = True
            retire_task(self.import_task)
            self.import_task = None
            dispose_ui(self)
            self.workspace.dispose()
        super().closeEvent(event)

    def _import_complete(self, dataset: object, *, warn_regions: bool = True) -> None:
        if self._closing:
            return
        self._scoped_dataset = None
        self._scope_unavailable = False
        self.state.set_dataset(dataset)
        self._apply_workspace_dataset(dataset)
        self.dataset_changed.emit(dataset)
        warnings = len(dataset.validation_report.warnings)
        self.statusBar().showMessage(f"Imported {len(dataset.frame)} rows with {warnings} validation warning(s).")
        overlap_warnings = [
            issue.message for issue in dataset.validation_report.warnings if issue.code == "region_coordinate_no_overlap"
        ]
        if warn_regions and overlap_warnings:
            QMessageBox.warning(self, "Region coordinate warning", "\n\n".join(overlap_warnings))

    @property
    def analysis_dataset(self):
        """Effective input of the cards and exports, separate from the original import."""
        if self._scope_unavailable:
            return None
        return self._scoped_dataset if self._scoped_dataset is not None else self.state.dataset

    def set_analysis_scope(self, dataset, *, force=False, unavailable=False):
        if not force and self._scoped_dataset is dataset and self._scope_unavailable == unavailable:
            return
        self._scoped_dataset = dataset
        self._scope_unavailable = unavailable
        effective = self.analysis_dataset
        if effective is not None or self.lazy:
            self._apply_workspace_dataset(effective,close_viewers=True)

    def _apply_workspace_dataset(self,dataset,*,close_viewers=False):
        if close_viewers and self._cards_ready:
            self.workspace.close_result_viewers()
        self.state.analysis_results.clear()
        self.state.active_sample_ids = [] if dataset is None else dataset.sample_values()
        self.state.active_filter_description = (f"ROI: {dataset.metadata['active_roi_name']}"
                                                if dataset is not None and 'active_roi_name' in dataset.metadata else "No filter")
        self._show_preview()
        if self.lazy:
            if self._cards_ready:
                self.workspace.queue_dataset(dataset)
            self.workspace.update_dataset(dataset)
            return
        self.workspace.image_overlay_panel.set_dataset(dataset)
        self.heatmap_panel.set_dataset(dataset)
        self.kmeans_panel.set_dataset(dataset)
        self.spatial_analysis_panel.set_dataset(dataset)
        self.batch_analysis_panel.set_dataset(dataset)
        self.hop_panel.set_dataset(dataset)
        self.workspace.update_dataset(dataset)

    def _store_spatial_result(self, name: str, result: object) -> None:
        """Retain structured spatial results so they can be redrawn or exported later."""

        if self._closing:
            return
        nearest = self.spatial_analysis_panel.nearest_panel
        self.state.analysis_results[name] = (nearest.pair_results
            if name == "nearest_neighbor" and len(getattr(nearest, "pair_results", ())) > 1 else result)

    def _invalidate_neighborhood_results(self) -> None:
        for key in ("kmeans", "interaction_network"):
            self.state.analysis_results.pop(key, None)

    def _open_module_parameters(self, module_id: str) -> None:
        from spatial_protein_app.services.batch_methods import METHOD_BY_ID
        task = METHOD_BY_ID.get(module_id)
        card_key = {"colocalization": "connections", "point_pattern": "ripley"}.get(module_id, module_id)
        if task is not None:
            module_id = task.module_id
            card_key = ({"grid": "grid_cooccurrence"}.get(task.method_id, task.method_id)
                        if module_id in {"colocalization", "point_pattern"} else module_id)
            spatial = self.spatial_analysis_panel
            panel = {
                "kmeans": self.kmeans_panel, "interaction_network": self.kmeans_panel,
                "tumor_immune_boundary": spatial.tumor_boundary_panel,
                "point_pattern": (spatial.point_pattern_panel.cpcf_panel if task.method_id == "cpcf" else
                    spatial.point_pattern_panel.local_panel if task.method_id == "local_pair_mixing" else spatial.point_pattern_panel),
                "colocalization": spatial.colocalization_panel.grid_panel if task.method_id == "grid" else None,
            }.get(module_id)
            if panel is not None and hasattr(panel, "sample"):
                sample = self.batch_analysis_panel.sample.currentData()
                index = panel.sample.findData(sample)
                if index >= 0:
                    panel.sample.setCurrentIndex(index)
            # Pages without their own single-Sample dropdown still configure
            # CellType VALUES for the explicitly selected Batch Sample.
            dataset = self.analysis_dataset
            sample = self.batch_analysis_panel.sample.currentData()
            mapping = dataset.field_mapping.get("sample_id") if dataset is not None else None
            if dataset is not None and mapping and sample is not None:
                subset = replace(dataset, frame=dataset.frame.loc[dataset.frame[mapping].astype(str).eq(str(sample))])
                selections = []
                if module_id == "cell_density":
                    selections = [(spatial.cell_density_panel.populations, dataset.field_mapping.get("classification_raw"))]
                elif module_id == "colocalization" and task.method_id == "connections":
                    coloc = spatial.colocalization_panel
                    selections = [(widget, coloc.phenotype_source.currentData())
                                  for widget in (coloc.participating_types, coloc.center_types)]
                elif module_id == "spatial_colocalization":
                    coloc = spatial.spatial_colocalization_panel
                    selections = [(coloc.populations, coloc.phenotype_source.currentData())]
                elif module_id == "nearest_neighbor":
                    nearest = spatial.nearest_panel
                    for i in range(nearest.samples.count()):
                        item = nearest.samples.item(i)
                        item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) == sample
                                           else Qt.CheckState.Unchecked)
                for widget, field in selections:
                    checked = {p.value for p in selected_populations(widget, field)}
                    populate_population_list(widget, subset, field, checked_values=checked)
        self.workspace.show_card(card_key)

    def _batch_running_changed(self, running: bool) -> None:
        self.import_page_button.setEnabled(not running)
        self.import_action.setEnabled(not running)
        self.workspace.upload_box.setEnabled(not running)
        for page in self.workspace.scrolls[1:]:
            page.setEnabled(not running)

    def _import_error(self, message: str, trace: str) -> None:
        if self._closing:
            return
        LOGGER.error("Tabular import failed: %s\n%s", message, trace)
        QMessageBox.critical(self, "Import failed", message)
        self.statusBar().showMessage("Import failed; check the source format, encoding, delimiter, and mapping.")

    def _show_preview(self) -> None:
        """Display a bounded data-table preview, retaining full data only in ProjectState."""

        dataset = self.analysis_dataset
        if dataset is None:
            self.data_preview_summary.setText("尚未载入细胞数据。")
            if self.lazy:
                self.populate_preview()
            return
        if self.lazy:
            if not self.workspace.preview.isHidden():
                self.populate_preview()
            else:
                self.preview_model.set_frame(dataset.frame.iloc[:0])
        else:
            frame = dataset.frame.head(500)
            self.data_table.setRowCount(len(frame))
            self.data_table.setColumnCount(len(frame.columns))
            self.data_table.setHorizontalHeaderLabels([str(column) for column in frame.columns])
            for row in range(len(frame)):
                for column, value in enumerate(frame.iloc[row]):
                    self.data_table.setItem(row, column, QTableWidgetItem(str(value)))
            self.data_table.resizeColumnsToContents()
        coordinates = ", ".join(
            dataset.field_mapping[role] for role in ("x", "y", "z") if role in dataset.field_mapping
        )
        cell_id = dataset.field_mapping.get("cell_id", "not mapped")
        classification = dataset.field_mapping.get("classification_raw", "not mapped")
        source_format = str(dataset.metadata.get("source_format", dataset.source_path.suffix.lstrip("."))).upper()
        region_lines = []
        for annotation in dataset.regions.values():
            bounds = ", ".join(f"{value:.3f}" for value in annotation.bounds)
            overlap = "yes" if annotation.metadata.get("overlaps_cell_bounds") else "no"
            origin = annotation.source_filename or ", ".join(annotation.metadata.get("source_names", []))
            region_lines.append(
                f"{annotation.role.display_name} — Source: {origin}; "
                f"Features: {annotation.feature_count}; Bounds: ({bounds}); Cell-bounds overlap: {overlap}"
            )
        region_summary = "\nRegion annotations:\n" + "\n".join(region_lines) if region_lines else "\nRegion annotations: none"
        self.data_preview_summary.setText(
            f"File: {dataset.source_path.name} | Format: {source_format} | Rows: {len(dataset.frame):,} | "
            f"Columns: {dataset.metadata.get('column_count', len(dataset.frame.columns))} | Coordinates: {coordinates} | "
            f"Units: {dataset.coordinate_unit} | "
            f"Cell ID: {cell_id} | Population / classification: {classification} | "
            f"Expression candidates: {len(dataset.expression_columns)} | Previewing first {min(500,len(dataset.frame))} rows"
            f"{region_summary}"
        )

    def populate_preview(self):
        if not self.lazy:
            return
        dataset = self.analysis_dataset
        if dataset is None:
            import pandas as pd

            self.preview_model.set_frame(pd.DataFrame())
        else:
            self.preview_model.set_frame(dataset.frame.head(500))
