"""Excel importer for object-level spatial measurement tables."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd
from openpyxl import load_workbook

from spatial_protein_app.io.base import ImportConfigurationError, ImportDataError, ImportPreview
from spatial_protein_app.io.schema_detector import detect_schema
from spatial_protein_app.io.tabular_common import build_spatial_dataset
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.import_config import ImportConfig

QUPATH_PROFILE_ID = "qupath_multiplex_cell_export_v1"
QUPATH_FIELD_MAPPING: dict[str, str] = {
    "sample_id": "Image",
    "cell_id": "Object ID",
    "object_type": "Object type",
    "classification_raw": "Classification",
    "parent_type": "Parent",
    "roi_type": "ROI",
    "x": "Centroid X μm",
    "y": "Centroid Y μm",
    "nucleus_area": "Nucleus: Area",
    "nucleus_perimeter": "Nucleus: Perimeter",
    "nucleus_circularity": "Nucleus: Circularity",
    "nucleus_max_caliper": "Nucleus: Max caliper",
    "nucleus_min_caliper": "Nucleus: Min caliper",
    "nucleus_eccentricity": "Nucleus: Eccentricity",
    "cell_area": "Cell: Area",
}
QUPATH_EXPRESSION_COLUMNS: dict[str, str] = {
    "CD74": "Nucleus: CD74 mean",
    "MIF": "Nucleus: MIF mean",
    "CXCR6": "Nucleus: CXCR6 mean",
    "CD8": "Nucleus: CD8 mean",
    "CD68": "Nucleus: CD68 mean",
    "FOLR2": "Nucleus: FOLR2 mean",
}
QUPATH_QC_COLUMNS: dict[str, str] = {
    "DAPI": "Nucleus: DAPI mean",
    "DAPI_1": "Nucleus: DAPI-1 mean",
}
LOGGER = logging.getLogger("spatial_protein_app.io.excel_importer")


class ExcelImporter:
    """Inspect and import Excel tabular workbooks."""

    supported_suffixes = {".xlsx", ".xlsm", ".xls"}

    def can_handle(self, path: Path) -> bool:
        """Return whether the source has an Excel suffix supported by this importer."""

        return path.suffix.lower() in self.supported_suffixes

    def inspect(self, path: Path) -> ImportPreview:
        """Return sheets, first-sheet preview, source headers, and editable mapping suggestions."""

        self._validate_path(path)
        try:
            workbook = pd.ExcelFile(path, engine=self._engine(path))
        except Exception as error:  # pandas errors vary by workbook corruption type.
            LOGGER.exception("Excel workbook could not be opened.")
            raise ImportDataError(f"Could not open Excel workbook '{path.name}': {error}") from error
        sheet_names = [str(sheet_name) for sheet_name in workbook.sheet_names]
        if not sheet_names:
            raise ImportDataError(f"Workbook '{path.name}' contains no worksheets.")
        selected_sheet = sheet_names[0]
        raw_headers = self._read_raw_headers(path, selected_sheet, 0)
        preview = self._read_frame(path, selected_sheet, 0, nrows=100)
        fields, expressions, morphology, qc, unit, profile = self._suggest_mapping(list(preview.columns), preview)
        return ImportPreview(
            path=path,
            sheet_names=sheet_names,
            selected_sheet=selected_sheet,
            headers=[str(column) for column in preview.columns],
            raw_headers=raw_headers,
            preview_frame=preview,
            suggested_field_mapping=fields,
            suggested_expression_columns=expressions,
            suggested_morphology_columns=morphology,
            suggested_qc_columns=qc,
            suggested_coordinate_unit=unit,
            profile_id=profile,
            source_format="excel",
            row_count=self._row_count(path, selected_sheet, 0),
            column_count=len(raw_headers),
        )

    def load(self, config: ImportConfig) -> SpatialDataset:
        """Load, validate, annotate, and optionally anonymize a configured Excel table."""

        self._validate_path(config.path)
        if config.header_row < 0:
            raise ImportConfigurationError("Header row must be zero or greater.")
        workbook = pd.ExcelFile(config.path, engine=self._engine(config.path))
        sheet_names = [str(sheet_name) for sheet_name in workbook.sheet_names]
        if config.sheet_name is None or config.sheet_name not in sheet_names:
            raise ImportConfigurationError(f"Worksheet '{config.sheet_name}' does not exist.")
        frame = self._read_frame(config.path, config.sheet_name, config.header_row)
        raw_headers = self._read_raw_headers(config.path, config.sheet_name, config.header_row)
        return build_spatial_dataset(
            frame,
            raw_headers,
            config,
            source_format="excel",
            source_metadata={"worksheet": config.sheet_name},
        )

    def _validate_path(self, path: Path) -> None:
        """Validate file existence and suffix before opening a workbook."""

        if not self.can_handle(path):
            raise ImportDataError("Supported Excel formats are .xlsx, .xlsm, and .xls.")
        if not path.is_file():
            raise ImportDataError(f"Excel file does not exist: {path}")

    @staticmethod
    def _read_frame(path: Path, sheet_name: str, header_row: int, nrows: int | None = None) -> pd.DataFrame:
        """Read values while retaining pandas' safe duplicate-header disambiguation."""

        return pd.read_excel(path, sheet_name=sheet_name, header=header_row, nrows=nrows, engine=ExcelImporter._engine(path))

    @staticmethod
    def _read_raw_headers(path: Path, sheet_name: str, header_row: int) -> list[str]:
        """Read unmodified Excel header cells to diagnose blank or duplicated names."""

        if path.suffix.lower() == ".xls":
            try:
                header = pd.read_excel(
                    path,
                    sheet_name=sheet_name,
                    header=None,
                    skiprows=header_row,
                    nrows=1,
                    engine="xlrd",
                )
            except Exception as error:
                raise ImportDataError(f"Could not read headers from worksheet '{sheet_name}': {error}") from error
            return ["" if pd.isna(value) else str(value) for value in header.iloc[0].tolist()]
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
            sheet = workbook[sheet_name]
            values = next(sheet.iter_rows(min_row=header_row + 1, max_row=header_row + 1, values_only=True))
            workbook.close()
        except Exception as error:
            raise ImportDataError(f"Could not read headers from worksheet '{sheet_name}': {error}") from error
        return ["" if value is None else str(value) for value in values]

    @staticmethod
    def _suggest_mapping(
        headers: list[str],
        preview: pd.DataFrame,
    ) -> tuple[dict[str, str], dict[str, str], list[str], dict[str, str], str, str | None]:
        """Suggest QuPath profile or conservative generic coordinate/ID mappings."""

        header_set = set(headers)
        qupath_columns = set(QUPATH_FIELD_MAPPING.values()) | set(QUPATH_EXPRESSION_COLUMNS.values())
        if qupath_columns.issubset(header_set):
            return (
                dict(QUPATH_FIELD_MAPPING),
                dict(QUPATH_EXPRESSION_COLUMNS),
                [
                    QUPATH_FIELD_MAPPING[role]
                    for role in (
                        "nucleus_area",
                        "nucleus_perimeter",
                        "nucleus_circularity",
                        "nucleus_max_caliper",
                        "nucleus_min_caliper",
                        "nucleus_eccentricity",
                        "cell_area",
                    )
                ],
                dict(QUPATH_QC_COLUMNS),
                "µm",
                QUPATH_PROFILE_ID,
            )
        detected = detect_schema(headers, preview)
        return (
            detected.field_mapping,
            detected.expression_columns,
            detected.morphology_columns,
            {},
            detected.coordinate_unit,
            None,
        )

    @staticmethod
    def _engine(path: Path) -> Literal["xlrd", "openpyxl"]:
        """Select the pandas engine required by the workbook container format."""

        return "xlrd" if path.suffix.lower() == ".xls" else "openpyxl"

    @staticmethod
    def _row_count(path: Path, sheet_name: str, header_row: int) -> int:
        first_column = pd.read_excel(
            path,
            sheet_name=sheet_name,
            header=header_row,
            usecols=[0],
            engine=ExcelImporter._engine(path),
        )
        return len(first_column)
