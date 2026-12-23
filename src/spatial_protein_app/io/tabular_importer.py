"""Dispatcher that presents Excel and CSV as one tabular import service."""

from __future__ import annotations

from pathlib import Path

from spatial_protein_app.io.base import DataImporter, ImportDataError, ImportPreview
from spatial_protein_app.io.csv_importer import CSVImporter
from spatial_protein_app.io.excel_importer import ExcelImporter
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.import_config import ImportConfig


class TabularDataImporter:
    """Select the format-specific reader, then return the unified data model."""

    def __init__(self) -> None:
        self.importers: tuple[DataImporter, ...] = (ExcelImporter(), CSVImporter())

    def can_handle(self, path: Path) -> bool:
        """Return whether any registered tabular reader supports the file."""

        return any(importer.can_handle(path) for importer in self.importers)

    def inspect(
        self,
        path: Path,
        *,
        delimiter: str | None = None,
        encoding: str | None = None,
        header_row: int = 0,
    ) -> ImportPreview:
        """Inspect a source with optional delimited-text overrides."""

        importer = self.importer_for(path)
        if isinstance(importer, CSVImporter):
            return importer.inspect(path, delimiter=delimiter, encoding=encoding, header_row=header_row)
        return importer.inspect(path)

    def load(self, config: ImportConfig) -> SpatialDataset:
        """Load through the matching reader into one SpatialDataset type."""

        return self.importer_for(config.path).load(config)

    def importer_for(self, path: Path) -> DataImporter:
        """Return a format reader or raise a user-facing unsupported-format error."""

        for importer in self.importers:
            if importer.can_handle(path):
                return importer
        raise ImportDataError(f"Unsupported table format '{path.suffix}'. Choose .xlsx, .xlsm, .xls, or .csv.")
