"""Editable Excel/CSV import dialog backed by the generic importer contract."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.io.base import ImportPreview
from spatial_protein_app.io.tabular_importer import TabularDataImporter
from spatial_protein_app.models.import_config import ImportConfig
from spatial_protein_app.models.regions import RegionRole, RegionSource
from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect


class ImportWizard(QDialog):
    """Choose a table and confirm source-independent semantic field mappings."""

    roles = ("x", "y", "z", "sample_id", "cell_id", "classification_raw", "roi_type")
    role_labels = {
        "x": "X coordinate",
        "y": "Y coordinate",
        "z": "Z coordinate (optional)",
        "sample_id": "Sample",
        "cell_id": "Object / Cell ID",
        "classification_raw": "Classification",
        "roi_type": "ROI",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import spatial table")
        self.resize(980, 860)
        self.importer = TabularDataImporter()
        self.path: Path | None = None
        self.preview: ImportPreview | None = None
        self.role_boxes: dict[str, QComboBox] = {}
        self._updating_delimiter = False

        layout = QVBoxLayout(self)
        browse_row = QHBoxLayout()
        self.path_label = QLabel("No data file selected")
        browse = QPushButton("Choose data file…")
        browse.clicked.connect(self._choose_file)
        browse_row.addWidget(self.path_label, 1)
        browse_row.addWidget(browse)
        layout.addLayout(browse_row)

        self.source_summary = QLabel("Select an Excel or CSV spatial table.")
        self.source_summary.setWordWrap(True)
        layout.addWidget(self.source_summary)

        self.form = QFormLayout()
        self.sheet_label = QLabel("Worksheet")
        self.sheet_box = QComboBox()
        self.form.addRow(self.sheet_label, self.sheet_box)
        self.header_row = QSpinBox()
        self.header_row.setMinimum(0)
        self.form.addRow("Header row (zero based)", self.header_row)
        self.delimiter_label = QLabel("Delimiter")
        self.delimiter_box = QComboBox()
        self.delimiter_box.currentIndexChanged.connect(self._delimiter_changed)
        self.form.addRow(self.delimiter_label, self.delimiter_box)
        self.encoding_label = QLabel("Not applicable")
        self.encoding_name_label = QLabel("Encoding")
        self.form.addRow(self.encoding_name_label, self.encoding_label)
        self.unit_box = QComboBox()
        self.unit_box.addItems(["unknown", "µm", "mm", "pixel"])
        self.form.addRow("Coordinate unit", self.unit_box)
        for role in self.roles:
            box = QComboBox()
            self.role_boxes[role] = box
            self.form.addRow(self.role_labels[role], box)
        self.expression_list = PopulationMultiSelect(selection_label="Expression / marker features")
        self.clear_expression_button = QPushButton("Clear")
        self.clear_expression_button.setObjectName("clear_expression_features_button")
        self.clear_expression_button.setToolTip("Clear all expression / marker feature selections")
        self.clear_expression_button.clicked.connect(lambda: self._clear_checks(self.expression_list))
        expression_row = QWidget()
        expression_layout = QHBoxLayout(expression_row)
        expression_layout.setContentsMargins(0, 0, 0, 0)
        expression_layout.addWidget(self.expression_list, 1)
        expression_layout.addWidget(self.clear_expression_button, 0, Qt.AlignmentFlag.AlignTop)
        self.form.addRow("Expression / marker features", expression_row)
        layout.addLayout(self.form)

        region_group = QGroupBox("Region annotations (optional)")
        region_layout = QVBoxLayout(region_group)
        region_note = QLabel("Add GeoJSON Polygon/MultiPolygon annotations in the same coordinate system as the cell table.")
        region_note.setWordWrap(True)
        region_layout.addWidget(region_note)
        self.region_table = QTableWidget(0, 2)
        self.region_table.setObjectName("region_annotations_table")
        self.region_table.setHorizontalHeaderLabels(["File", "Role"])
        self.region_table.setMaximumHeight(130)
        self.region_table.horizontalHeader().setStretchLastSection(True)
        region_layout.addWidget(self.region_table)
        region_buttons = QHBoxLayout()
        self.add_region_button = QPushButton("Add region…")
        self.add_region_button.setObjectName("add_region_button")
        self.add_region_button.clicked.connect(self._choose_region)
        self.remove_region_button = QPushButton("Remove")
        self.remove_region_button.setObjectName("remove_region_button")
        self.remove_region_button.clicked.connect(self.remove_selected_regions)
        region_buttons.addWidget(self.add_region_button)
        region_buttons.addWidget(self.remove_region_button)
        region_buttons.addStretch(1)
        region_layout.addLayout(region_buttons)
        layout.addWidget(region_group)

        self.preview_note = QLabel("Previewing the first rows only; analyses use the full imported table.")
        layout.addWidget(self.preview_note)
        self.preview_table = QTableWidget()
        self.preview_table.setMaximumHeight(260)
        layout.addWidget(self.preview_table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Confirm import")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._show_format_controls(False)

    @staticmethod
    def _clear_checks(items: PopulationMultiSelect) -> None:
        """Clear every checkbox in one import-feature list."""

        for index in range(items.count()):
            items.item(index).setCheckState(Qt.CheckState.Unchecked)

    def selected_config(self) -> ImportConfig:
        """Return the user-confirmed mapping for either Excel or CSV."""

        if self.path is None or self.preview is None:
            raise ValueError("Choose a data file before importing.")
        mapping = {
            role: box.currentData()
            for role, box in self.role_boxes.items()
            if isinstance(box.currentData(), str) and box.currentData()
        }
        if "x" not in mapping or "y" not in mapping:
            raise ValueError("Select both X and Y columns before importing.")
        suggested_by_column = {column: label for label, column in self.preview.suggested_expression_columns.items()}
        expression_columns = {
            suggested_by_column.get(str(item.data(Qt.ItemDataRole.UserRole)), item.text()): str(item.data(Qt.ItemDataRole.UserRole))
            for index in range(self.expression_list.count())
            if (item := self.expression_list.item(index)).checkState() is Qt.CheckState.Checked
        }
        morphology_columns = list(self.preview.suggested_morphology_columns)
        morphology_columns = [column for column in morphology_columns if column not in expression_columns.values()]
        delimiter = self.delimiter_box.currentData() if self.preview.source_format == "csv" else None
        return ImportConfig(
            path=self.path,
            sheet_name=self.sheet_box.currentText() if self.preview.source_format == "excel" else None,
            header_row=self.header_row.value(),
            field_mapping=mapping,
            expression_columns=expression_columns,
            morphology_columns=morphology_columns,
            qc_columns=dict(self.preview.suggested_qc_columns),
            coordinate_unit=self.unit_box.currentText(),
            anonymize_sample_ids=True,
            profile_id=self.preview.profile_id,
            source_format=self.preview.source_format,
            encoding=self.preview.encoding,
            delimiter=str(delimiter) if delimiter else self.preview.delimiter,
            region_sources=self.selected_region_sources(),
        )

    def selected_region_sources(self) -> tuple[RegionSource, ...]:
        """Return all optional GeoJSON rows with their current role selections."""

        sources: list[RegionSource] = []
        for row in range(self.region_table.rowCount()):
            item = self.region_table.item(row, 0)
            role_box = self.region_table.cellWidget(row, 1)
            if item is None or not isinstance(role_box, QComboBox):
                continue
            path = item.data(Qt.ItemDataRole.UserRole)
            role = role_box.currentData()
            if isinstance(path, str) and isinstance(role, str):
                sources.append(RegionSource(Path(path), RegionRole(role)))
        return tuple(sources)

    def add_region_path(self, path: Path, role: RegionRole = RegionRole.OTHER) -> None:
        """Add one annotation row; parsing occurs with the full table import."""

        if path.suffix.lower() != ".geojson":
            raise ValueError("Region annotation must be a .geojson file.")
        row = self.region_table.rowCount()
        self.region_table.insertRow(row)
        item = QTableWidgetItem(path.name)
        item.setData(Qt.ItemDataRole.UserRole, str(path))
        item.setToolTip(str(path))
        self.region_table.setItem(row, 0, item)
        role_box = QComboBox()
        for candidate in RegionRole:
            role_box.addItem(candidate.display_name, candidate)
        role_box.setCurrentIndex(role_box.findData(role))
        self.region_table.setCellWidget(row, 1, role_box)
        self.region_table.selectRow(row)

    def remove_selected_regions(self) -> None:
        """Remove selected annotation rows without affecting the cell-table selection."""

        rows = sorted({index.row() for index in self.region_table.selectedIndexes()}, reverse=True)
        if not rows and self.region_table.currentRow() >= 0:
            rows = [self.region_table.currentRow()]
        for row in rows:
            self.region_table.removeRow(row)

    def load_path(self, path: Path) -> None:
        """Inspect a selected path and populate the shared mapping controls."""

        self.path = path
        self.preview = self.importer.inspect(path, header_row=self.header_row.value())
        self._apply_preview()

    def _choose_file(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select spatial table",
            filter=(
                "All supported files (*.xlsx *.xlsm *.xls *.csv);;"
                "Excel files (*.xlsx *.xlsm *.xls);;CSV files (*.csv)"
            ),
        )
        if filename:
            self.load_path(Path(filename))

    def _choose_region(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select region annotation",
            filter="GeoJSON files (*.geojson)",
        )
        if filename:
            self.add_region_path(Path(filename))

    def _apply_preview(self) -> None:
        assert self.path is not None and self.preview is not None
        self.path_label.setText(self.path.name)
        is_csv = self.preview.source_format == "csv"
        self._show_format_controls(is_csv)
        self.sheet_box.clear()
        self.sheet_box.addItems(self.preview.sheet_names)
        self.unit_box.setCurrentText(self.preview.suggested_coordinate_unit)
        self.encoding_label.setText(self.preview.encoding or "Not applicable")
        self._updating_delimiter = True
        self.delimiter_box.clear()
        if is_csv:
            detected = self.preview.delimiter or ","
            self.delimiter_box.addItem(f"Auto detected ({self._delimiter_name(detected)})", detected)
            for label, delimiter in (("Comma (,)", ","), ("Semicolon (;)", ";"), ("Tab", "\t")):
                if delimiter != detected:
                    self.delimiter_box.addItem(label, delimiter)
        self._updating_delimiter = False
        for role, box in self.role_boxes.items():
            box.clear()
            box.addItem("— not mapped —", "")
            for header in self.preview.headers:
                box.addItem(header, header)
            suggestion = self.preview.suggested_field_mapping.get(role, "")
            box.setCurrentIndex(max(0, box.findData(suggestion)))

        self.expression_list.begin_update()
        self.expression_list.clear()
        selected_expressions = set(self.preview.suggested_expression_columns.values())
        for header in self.preview.headers:
            item = self._check_item(header, header in selected_expressions)
            self.expression_list.addItem(item)
        self.expression_list.end_update()
        rows = f"{self.preview.row_count:,}" if self.preview.row_count is not None else "unknown"
        columns = self.preview.column_count if self.preview.column_count is not None else len(self.preview.headers)
        coordinates = ", ".join(
            self.preview.suggested_field_mapping[role]
            for role in ("x", "y", "z")
            if role in self.preview.suggested_field_mapping
        ) or "manual selection required"
        self.source_summary.setText(
            f"File: {self.path.name} | Format: {self.preview.source_format.upper()} | Rows: {rows} | "
            f"Columns: {columns} | Coordinates: {coordinates} | "
            f"Expression candidates: {len(self.preview.suggested_expression_columns)}"
        )
        shown = min(20, len(self.preview.preview_frame))
        self.preview_note.setText(f"Previewing first {shown} rows here; the full {rows}-row table will be used for analysis.")
        self._fill_preview()

    def _delimiter_changed(self) -> None:
        if self._updating_delimiter or self.path is None or self.preview is None or self.preview.source_format != "csv":
            return
        delimiter = self.delimiter_box.currentData()
        if not isinstance(delimiter, str):
            return
        self.preview = self.importer.inspect(
            self.path,
            delimiter=delimiter,
            encoding=self.preview.encoding,
            header_row=self.header_row.value(),
        )
        self._apply_preview()

    def _show_format_controls(self, is_csv: bool) -> None:
        self.sheet_label.setVisible(not is_csv)
        self.sheet_box.setVisible(not is_csv)
        self.delimiter_label.setVisible(is_csv)
        self.delimiter_box.setVisible(is_csv)
        self.encoding_name_label.setVisible(is_csv)
        self.encoding_label.setVisible(is_csv)

    def _fill_preview(self) -> None:
        assert self.preview is not None
        frame = self.preview.preview_frame
        row_count = min(20, len(frame))
        self.preview_table.setRowCount(row_count)
        self.preview_table.setColumnCount(len(frame.columns))
        self.preview_table.setHorizontalHeaderLabels([str(column) for column in frame.columns])
        for row in range(row_count):
            for column, value in enumerate(frame.iloc[row]):
                self.preview_table.setItem(row, column, QTableWidgetItem(str(value)))
        self.preview_table.resizeColumnsToContents()

    @staticmethod
    def _check_item(header: str, checked: bool) -> QListWidgetItem:
        item = QListWidgetItem(header)
        item.setData(Qt.ItemDataRole.UserRole, header)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        return item

    @staticmethod
    def _delimiter_name(delimiter: str) -> str:
        return "tab" if delimiter == "\t" else delimiter
