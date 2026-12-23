"""Delimited-text importer for single-cell and object-level spatial tables."""

from __future__ import annotations

import codecs
import csv
import logging
from pathlib import Path

import pandas as pd

from spatial_protein_app.io.base import ImportConfigurationError, ImportDataError, ImportPreview
from spatial_protein_app.io.schema_detector import detect_schema
from spatial_protein_app.io.tabular_common import build_spatial_dataset
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.import_config import ImportConfig

LOGGER = logging.getLogger("spatial_protein_app.io.csv_importer")
SUPPORTED_DELIMITERS = (",", ";", "\t")
ENCODING_CANDIDATES = ("utf-8-sig", "utf-8", "gb18030")


class CSVImporter:
    """Inspect and import comma, semicolon, or tab-delimited `.csv` files."""

    supported_suffixes = {".csv"}

    def can_handle(self, path: Path) -> bool:
        """Return whether this importer handles the supplied extension."""

        return path.suffix.lower() in self.supported_suffixes

    def inspect(
        self,
        path: Path,
        *,
        delimiter: str | None = None,
        encoding: str | None = None,
        header_row: int = 0,
    ) -> ImportPreview:
        """Detect text settings and return a bounded preview with role suggestions."""

        self._validate_path(path)
        selected_encoding = encoding or self._detect_encoding(path)
        selected_delimiter = delimiter or self._detect_delimiter(path, selected_encoding)
        self._validate_delimiter(selected_delimiter)
        try:
            raw_headers = self._read_raw_headers(path, selected_encoding, selected_delimiter, header_row)
            preview = self._read_frame(
                path,
                selected_encoding,
                selected_delimiter,
                header_row,
                nrows=500,
            )
            if len(preview.columns) < 2:
                raise ImportDataError("CSV delimiter detection produced fewer than two columns.")
            row_count = self._row_count(path, selected_encoding, selected_delimiter, header_row)
        except ImportDataError:
            raise
        except Exception as error:
            LOGGER.exception("CSV inspection failed for %s", path)
            raise self._read_error(path, error) from error
        headers = [str(column) for column in preview.columns]
        detected = detect_schema(headers, preview)
        return ImportPreview(
            path=path,
            sheet_names=[],
            selected_sheet=None,
            headers=headers,
            raw_headers=raw_headers,
            preview_frame=preview,
            suggested_field_mapping=detected.field_mapping,
            suggested_expression_columns=detected.expression_columns,
            suggested_morphology_columns=detected.morphology_columns,
            suggested_coordinate_unit=detected.coordinate_unit,
            source_format="csv",
            encoding=selected_encoding,
            delimiter=selected_delimiter,
            row_count=row_count,
            column_count=len(raw_headers),
        )

    def load(self, config: ImportConfig) -> SpatialDataset:
        """Read a configured CSV and pass it through shared mapping and validation."""

        self._validate_path(config.path)
        if config.header_row < 0:
            raise ImportConfigurationError("Header row must be zero or greater.")
        encoding = config.encoding or self._detect_encoding(config.path)
        delimiter = config.delimiter or self._detect_delimiter(config.path, encoding)
        self._validate_delimiter(delimiter)
        try:
            raw_headers = self._read_raw_headers(config.path, encoding, delimiter, config.header_row)
            frame = self._read_frame(config.path, encoding, delimiter, config.header_row)
        except Exception as error:
            LOGGER.exception("CSV loading failed for %s", config.path)
            raise self._read_error(config.path, error) from error
        resolved = ImportConfig(
            path=config.path,
            sheet_name=None,
            header_row=config.header_row,
            field_mapping=config.field_mapping,
            expression_columns=config.expression_columns,
            morphology_columns=config.morphology_columns,
            qc_columns=config.qc_columns,
            coordinate_unit=config.coordinate_unit,
            missing_value_strategy=config.missing_value_strategy,
            anonymize_sample_ids=config.anonymize_sample_ids,
            profile_id=config.profile_id,
            source_format="csv",
            encoding=encoding,
            delimiter=delimiter,
            region_sources=config.region_sources,
        )
        return build_spatial_dataset(
            frame,
            raw_headers,
            resolved,
            source_format="csv",
            source_metadata={"encoding": encoding, "delimiter": delimiter, "worksheet": None},
        )

    def _validate_path(self, path: Path) -> None:
        if not self.can_handle(path):
            raise ImportDataError("CSV importer only accepts .csv files.")
        if not path.is_file():
            raise ImportDataError(f"CSV file does not exist: {path}")

    @staticmethod
    def _validate_delimiter(delimiter: str) -> None:
        if delimiter not in SUPPORTED_DELIMITERS:
            raise ImportConfigurationError("Delimiter must be comma, semicolon, or tab.")

    @staticmethod
    def _read_frame(
        path: Path,
        encoding: str,
        delimiter: str,
        header_row: int,
        nrows: int | None = None,
    ) -> pd.DataFrame:
        return pd.read_csv(
            path,
            encoding=encoding,
            sep=delimiter,
            header=header_row,
            nrows=nrows,
            low_memory=False,
        )

    @staticmethod
    def _read_raw_headers(path: Path, encoding: str, delimiter: str, header_row: int) -> list[str]:
        try:
            with path.open("r", encoding=encoding, newline="") as stream:
                reader = csv.reader(stream, delimiter=delimiter)
                row: list[str] | None = None
                for _ in range(header_row + 1):
                    row = next(reader)
        except (OSError, UnicodeError, csv.Error, StopIteration) as error:
            raise ImportDataError(f"Could not read the CSV header row: {error}") from error
        return [str(value) for value in row or []]

    @staticmethod
    def _row_count(path: Path, encoding: str, delimiter: str, header_row: int) -> int:
        first_column = pd.read_csv(
            path,
            encoding=encoding,
            sep=delimiter,
            header=header_row,
            usecols=[0],
            low_memory=False,
        )
        return len(first_column)

    @staticmethod
    def _detect_encoding(path: Path) -> str:
        for encoding in ENCODING_CANDIDATES:
            decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
            try:
                with path.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        decoder.decode(chunk)
                    decoder.decode(b"", final=True)
            except UnicodeDecodeError:
                continue
            return encoding
        raise ImportDataError("无法读取 CSV 文件：文件编码不是受支持的 UTF-8/GB18030。详细错误已写入日志。")

    @staticmethod
    def _detect_delimiter(path: Path, encoding: str) -> str:
        try:
            with path.open("r", encoding=encoding, newline="") as stream:
                sample = stream.read(65536)
            delimiter = csv.Sniffer().sniff(sample, delimiters="".join(SUPPORTED_DELIMITERS)).delimiter
        except (OSError, UnicodeError, csv.Error) as error:
            raise ImportDataError(f"无法识别 CSV 分隔符（支持逗号、分号和制表符）：{error}") from error
        if delimiter not in SUPPORTED_DELIMITERS:
            raise ImportDataError("无法识别 CSV 分隔符；请在导入预览中手动选择。")
        return delimiter

    @staticmethod
    def _read_error(path: Path, error: Exception) -> ImportDataError:
        return ImportDataError(
            f"无法读取 CSV 文件 '{path.name}'。可能原因：编码不受支持、文件损坏、"
            f"分隔符无法识别，或文件格式与扩展名不一致。详细信息：{error}"
        )
