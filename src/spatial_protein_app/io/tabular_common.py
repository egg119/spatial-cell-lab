"""Shared post-read processing for Excel and delimited text tables."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd

from spatial_protein_app.io.base import ImportConfigurationError, ImportDataError
from spatial_protein_app.io.geojson_importer import enrich_spatial_dataset
from spatial_protein_app.io.schema_detector import build_column_roles
from spatial_protein_app.io.validation import (
    IssueSeverity,
    apply_missing_value_strategy,
    parse_classification_markers,
    validate_frame,
)
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.import_config import ImportConfig


def build_spatial_dataset(
    frame: pd.DataFrame,
    raw_headers: list[str],
    config: ImportConfig,
    *,
    source_format: str,
    source_metadata: dict[str, Any] | None = None,
) -> SpatialDataset:
    """Validate and normalize a read table without depending on its file format."""

    if frame.empty:
        raise ImportDataError("The selected table contains no data rows.")
    mapping = dict(config.field_mapping)
    expressions = dict(config.expression_columns)
    morphology = [column for column in dict.fromkeys(config.morphology_columns) if column not in expressions.values()]
    frame = frame.copy()
    frame.insert(0, _unique_column(frame, "source_row_number"), range(config.header_row + 2, config.header_row + 2 + len(frame)))
    report = validate_frame(frame, mapping, expressions, raw_headers)
    if not report.is_valid:
        messages = "; ".join(issue.message for issue in report.errors)
        raise ImportConfigurationError(f"Import cannot continue: {messages}")

    selected_columns = [mapping["x"], mapping["y"], *expressions.values()]
    frame = apply_missing_value_strategy(frame, selected_columns, config.missing_value_strategy)
    classification_column = mapping.get("classification_raw")
    if classification_column in frame.columns and _contains_marker_classification(frame[classification_column]):
        parsed, warnings = parse_classification_markers(frame[classification_column])
        for column in parsed.columns:
            if column != "classification_raw":
                frame[column] = parsed[column]
        for warning in warnings:
            report.add(IssueSeverity.WARNING, "classification_format", warning, classification_column)

    sample_mapping: dict[str, str] = {}
    sample_column = mapping.get("sample_id")
    if sample_column is not None and sample_column in frame.columns:
        if config.anonymize_sample_ids:
            frame, sample_mapping = anonymize_samples(frame, sample_column)
    else:
        sample_column = _unique_column(frame, "sample_id")
        source_sample = config.path.stem
        sample_value = "sample_001" if config.anonymize_sample_ids else source_sample
        frame[sample_column] = sample_value
        mapping["sample_id"] = sample_column
        if config.anonymize_sample_ids:
            sample_mapping[source_sample] = sample_value
    report.sample_counts = {
        str(key): int(value) for key, value in frame[sample_column].fillna("<missing>").value_counts().items()
    }

    column_roles = build_column_roles([str(column) for column in frame.columns], mapping, expressions, morphology)
    metadata: dict[str, Any] = {
        "source_file": str(config.path),
        "source_format": source_format,
        "encoding": config.encoding,
        "delimiter": config.delimiter,
        "row_count": len(frame),
        "column_count": len(raw_headers),
        "field_mapping": dict(mapping),
        "coordinate_unit": config.coordinate_unit,
        "expression_columns": dict(expressions),
        "morphology_columns": list(morphology),
        "classification_column": mapping.get("classification_raw"),
        "import_time": datetime.now(UTC).isoformat(),
    }
    metadata.update(source_metadata or {})
    dataset = SpatialDataset(
        frame=frame,
        field_mapping=mapping,
        expression_columns=expressions,
        coordinate_unit=config.coordinate_unit,
        source_path=config.path,
        sheet_name=config.sheet_name,
        validation_report=report,
        profile_id=config.profile_id,
        sample_id_mapping=sample_mapping,
        morphology_columns=morphology,
        column_roles=column_roles,
        metadata=metadata,
    )
    return enrich_spatial_dataset(dataset, config.region_sources)


def anonymize_samples(frame: pd.DataFrame, sample_column: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Replace source sample labels with deterministic anonymous IDs."""

    result = frame.copy()
    original_values = result[sample_column].fillna("<missing>").astype(str)
    unique_values = sorted(original_values.unique().tolist())
    mapping = {value: f"sample_{index:03d}" for index, value in enumerate(unique_values, start=1)}
    result[sample_column] = original_values.map(mapping)
    return result, mapping


def _unique_column(frame: pd.DataFrame, base: str) -> str:
    if base not in frame.columns:
        return base
    suffix = 2
    while f"{base}_{suffix}" in frame.columns:
        suffix += 1
    return f"{base}_{suffix}"


def _contains_marker_classification(values: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(values):
        return False
    sample = values.dropna().astype(str).head(500)
    return bool(sample.str.contains(r"CD74|MIF|CXCR6|CD8|CD68|FOLR2|negative", case=False, regex=True).any())
