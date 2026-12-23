"""Configuration supplied by an import-wizard or a non-GUI caller."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from spatial_protein_app.models.regions import RegionSource


class MissingValueStrategy(StrEnum):
    """Explicit handling strategies for rows required by an analysis."""

    DROP_ROWS = "drop_rows"
    MEDIAN_IMPUTE = "median_impute"
    ZERO_IMPUTE = "zero_impute"
    KEEP_EXCLUDE_FROM_ANALYSIS = "keep_exclude_from_analysis"


@dataclass(frozen=True, slots=True)
class ImportConfig:
    """Selected tabular source and columns assigned to standard analysis roles."""

    path: Path
    sheet_name: str | None = None
    header_row: int = 0
    field_mapping: dict[str, str] = field(default_factory=dict)
    expression_columns: dict[str, str] = field(default_factory=dict)
    morphology_columns: list[str] = field(default_factory=list)
    qc_columns: dict[str, str] = field(default_factory=dict)
    coordinate_unit: str = "unknown"
    missing_value_strategy: MissingValueStrategy = MissingValueStrategy.KEEP_EXCLUDE_FROM_ANALYSIS
    anonymize_sample_ids: bool = False
    profile_id: str | None = None
    source_format: str | None = None
    encoding: str | None = None
    delimiter: str | None = None
    region_sources: tuple[RegionSource, ...] = ()

    def required_columns(self) -> list[str]:
        """Return source columns needed by the selected mapping without duplicates."""

        return list(
            dict.fromkeys(
                [
                    *self.field_mapping.values(),
                    *self.expression_columns.values(),
                    *self.morphology_columns,
                    *self.qc_columns.values(),
                ]
            )
        )
