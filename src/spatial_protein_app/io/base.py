"""Minimal importer interface shared by current and future formats."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pandas as pd

from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.import_config import ImportConfig


class DataImporter(Protocol):
    """A source-format importer with inspection before loading."""

    def can_handle(self, path: Path) -> bool:
        """Return whether this importer handles the supplied source path."""

    def inspect(self, path: Path) -> ImportPreview:
        """Read lightweight source metadata and a user-visible preview."""

    def load(self, config: ImportConfig) -> SpatialDataset:
        """Load a configured source into the unified dataset model."""


class ImportConfigurationError(ValueError):
    """Raised when user-selected import settings cannot produce a valid dataset."""


class ImportDataError(ValueError):
    """Raised when source data cannot be interpreted safely."""


@dataclass(slots=True)
class ImportPreview:
    """Tabular-source metadata used by the editable mapping wizard."""

    path: Path
    sheet_names: list[str]
    selected_sheet: str | None
    headers: list[str]
    raw_headers: list[str]
    preview_frame: pd.DataFrame
    suggested_field_mapping: dict[str, str] = field(default_factory=dict)
    suggested_expression_columns: dict[str, str] = field(default_factory=dict)
    suggested_morphology_columns: list[str] = field(default_factory=list)
    suggested_qc_columns: dict[str, str] = field(default_factory=dict)
    suggested_coordinate_unit: str = "unknown"
    profile_id: str | None = None
    source_format: str = "excel"
    encoding: str | None = None
    delimiter: str | None = None
    row_count: int | None = None
    column_count: int | None = None
