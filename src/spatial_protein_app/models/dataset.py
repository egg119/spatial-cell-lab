"""In-memory representation of a validated spatial object table."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from spatial_protein_app.models.column_roles import ColumnRole
from spatial_protein_app.models.regions import RegionAnnotation, RegionRole

if TYPE_CHECKING:
    from spatial_protein_app.io.validation import ValidationReport


@dataclass(slots=True)
class SpatialDataset:
    """A normalized, provenance-preserving spatial dataset ready for analysis."""

    frame: pd.DataFrame
    field_mapping: dict[str, str]
    expression_columns: dict[str, str]
    coordinate_unit: str
    source_path: Path
    sheet_name: str | None
    validation_report: ValidationReport
    profile_id: str | None = None
    sample_id_mapping: dict[str, str] = field(default_factory=dict)
    morphology_columns: list[str] = field(default_factory=list)
    column_roles: dict[str, ColumnRole] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    regions: dict[str, RegionAnnotation] = field(default_factory=dict)

    @property
    def cells(self) -> pd.DataFrame:
        """Return the cell table through the unified spatial-dataset vocabulary."""

        return self.frame

    def get_region(self, role: str | RegionRole) -> RegionAnnotation | None:
        """Return one parsed logical region without rereading its source file."""

        key = role.value if isinstance(role, RegionRole) else str(role).casefold()
        return self.regions.get(key)

    @property
    def x_column(self) -> str:
        """Return the mapped x-coordinate source column."""

        return self.field_mapping["x"]

    @property
    def y_column(self) -> str:
        """Return the mapped y-coordinate source column."""

        return self.field_mapping["y"]

    def sample_values(self) -> list[str]:
        """Return sorted sample IDs, or a single implicit sample when unmapped."""

        sample_column = self.field_mapping.get("sample_id")
        if sample_column is None:
            return ["sample_001"]
        return sorted(self.frame[sample_column].dropna().astype(str).unique().tolist())
