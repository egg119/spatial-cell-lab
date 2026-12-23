"""Validation and safe classification parsing for imported object tables."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd

from spatial_protein_app.models.import_config import MissingValueStrategy


class IssueSeverity(StrEnum):
    """Severity levels shown to users before import confirmation."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One human-readable validation finding."""

    severity: IssueSeverity
    code: str
    message: str
    column: str | None = None


@dataclass(slots=True)
class ValidationReport:
    """Structured import validation result suitable for GUI display and logging."""

    total_rows: int
    valid_coordinate_rows: int
    issues: list[ValidationIssue] = field(default_factory=list)
    sample_counts: dict[str, int] = field(default_factory=dict)
    coordinate_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def errors(self) -> list[ValidationIssue]:
        """Return blocking validation errors."""

        return [issue for issue in self.issues if issue.severity is IssueSeverity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Return non-blocking validation warnings."""

        return [issue for issue in self.issues if issue.severity is IssueSeverity.WARNING]

    @property
    def is_valid(self) -> bool:
        """Return whether no blocking validation errors were found."""

        return not self.errors

    def add(self, severity: IssueSeverity, code: str, message: str, column: str | None = None) -> None:
        """Append a validation finding."""

        self.issues.append(ValidationIssue(severity, code, message, column))


MARKERS: tuple[str, ...] = ("CD74", "MIF", "CXCR6", "CD8", "CD68", "FOLR2")


def normalize_classification(value: object) -> str:
    """Normalize whitespace and separator noise without assigning a cell type."""

    if value is None or value is pd.NA or (isinstance(value, float | np.floating) and np.isnan(value)):
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return re.sub(r"\s*:\s*", ": ", text).strip(" :")


def parse_classification_markers(values: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Return normalized six-marker positivity flags and non-fatal format warnings."""

    normalized = values.map(normalize_classification)
    result = pd.DataFrame(index=values.index)
    result["classification_raw"] = values
    result["classification_normalized"] = normalized
    warnings: list[str] = []
    for marker in MARKERS:
        pattern = re.compile(
            rf"\b{re.escape(marker)}\b\s*(?::\s*)?positive\b",
            re.IGNORECASE,
        )
        result[f"is_{marker.lower()}_positive"] = normalized.map(lambda text, marker_pattern=pattern: bool(marker_pattern.search(text)))
    malformed = normalized.str.contains(
        r"\b(?:CD74|MIF|CXCR6|CD8|CD68|FOLR2)\b\s*(?::\s*)?positive\s*:\s*positive\b",
        case=False,
        regex=True,
    )
    for index in normalized[malformed].index[:10]:
        warnings.append(f"Row {index}: repeated 'positive' token in Classification; marker was still parsed.")
    negative = normalized.str.fullmatch("negative", case=False)
    if negative.any():
        flag_columns = [f"is_{marker.lower()}_positive" for marker in MARKERS]
        result.loc[negative, flag_columns] = False
    return result, warnings


def apply_missing_value_strategy(frame: pd.DataFrame, columns: Iterable[str], strategy: MissingValueStrategy) -> pd.DataFrame:
    """Apply an explicit missing-value policy to selected numeric analysis columns."""

    selected = list(dict.fromkeys(columns))
    result = frame.copy()
    if strategy is MissingValueStrategy.KEEP_EXCLUDE_FROM_ANALYSIS:
        return result
    if strategy is MissingValueStrategy.DROP_ROWS:
        return result.dropna(subset=selected).copy()
    if strategy is MissingValueStrategy.ZERO_IMPUTE:
        result.loc[:, selected] = result.loc[:, selected].fillna(0.0)
        return result
    if strategy is MissingValueStrategy.MEDIAN_IMPUTE:
        for column in selected:
            result.loc[:, column] = result[column].fillna(result[column].median())
        return result
    raise ValueError(f"Unsupported missing-value strategy: {strategy}")


def validate_frame(
    frame: pd.DataFrame,
    field_mapping: dict[str, str],
    expression_columns: dict[str, str],
    raw_headers: list[str] | None = None,
) -> ValidationReport:
    """Validate mapped coordinates, measurements, duplicates, and basic quality signals."""

    report = ValidationReport(total_rows=len(frame), valid_coordinate_rows=0)
    _validate_headers(frame, raw_headers, report)
    required_roles = ("x", "y")
    for role in required_roles:
        if role not in field_mapping:
            report.add(
                IssueSeverity.ERROR,
                "missing_mapping",
                f"Required {role.upper()} mapping is not selected.",
            )
        elif field_mapping[role] not in frame.columns:
            report.add(
                IssueSeverity.ERROR,
                "missing_column",
                f"Mapped {role.upper()} column '{field_mapping[role]}' was not found.",
                field_mapping[role],
            )
    if report.errors:
        return report

    coordinate_columns = [field_mapping["x"], field_mapping["y"]]
    all_coordinate_columns = [*coordinate_columns]
    if (z_column := field_mapping.get("z")) is not None and z_column in frame.columns:
        all_coordinate_columns.append(z_column)
    for column in all_coordinate_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].isna() | ~np.isfinite(frame[column].to_numpy(dtype=float))
        if invalid.any():
            report.add(
                IssueSeverity.WARNING,
                "invalid_coordinate",
                (f"{int(invalid.sum())} rows have missing, non-numeric, or infinite {column} values."),
                column,
            )
        valid_values = frame.loc[~invalid, column]
        if not valid_values.empty:
            report.coordinate_ranges[column] = (
                float(valid_values.min()),
                float(valid_values.max()),
            )

    valid_coordinates = frame[coordinate_columns].notna().all(axis=1)
    valid_coordinates &= np.isfinite(frame[coordinate_columns].to_numpy(dtype=float)).all(axis=1)
    report.valid_coordinate_rows = int(valid_coordinates.sum())
    if report.valid_coordinate_rows == 0:
        report.add(
            IssueSeverity.ERROR,
            "no_valid_coordinates",
            "No rows contain valid finite X and Y coordinates.",
        )

    for label, column in expression_columns.items():
        if column not in frame.columns:
            report.add(
                IssueSeverity.ERROR,
                "missing_expression_column",
                f"Expression '{label}' is missing: {column}.",
                column,
            )
            continue
        converted = pd.to_numeric(frame[column], errors="coerce")
        newly_invalid = converted.isna() & frame[column].notna()
        if newly_invalid.any():
            report.add(
                IssueSeverity.WARNING,
                "non_numeric_expression",
                f"Expression '{label}' has {int(newly_invalid.sum())} non-numeric values.",
                column,
            )
        non_finite = converted.notna() & ~np.isfinite(converted.to_numpy(dtype=float))
        if non_finite.any():
            report.add(
                IssueSeverity.WARNING,
                "non_finite_expression",
                f"Expression '{label}' has {int(non_finite.sum())} infinite value(s); they were marked missing.",
                column,
            )
            converted = converted.mask(non_finite)
        frame[column] = converted
        _warn_constant_and_outliers(frame, column, report)

    cell_id = field_mapping.get("cell_id")
    if cell_id in frame.columns and frame[cell_id].duplicated().any():
        report.add(
            IssueSeverity.WARNING,
            "duplicate_cell_id",
            f"{int(frame[cell_id].duplicated().sum())} duplicated cell/object IDs found.",
            cell_id,
        )
    duplicate_coordinates = frame.loc[valid_coordinates, coordinate_columns].duplicated().sum()
    if duplicate_coordinates:
        report.add(
            IssueSeverity.WARNING,
            "duplicate_coordinates",
            f"{int(duplicate_coordinates)} records share identical X/Y coordinates.",
        )

    duplicate_basis = frame.drop(columns=[column for column in frame.columns if str(column).startswith("source_row_number")])
    duplicate_rows = int(duplicate_basis.duplicated().sum())
    if duplicate_rows:
        report.add(
            IssueSeverity.WARNING,
            "duplicate_rows",
            f"{duplicate_rows} completely duplicated data row(s) found.",
        )

    sample_id = field_mapping.get("sample_id")
    if sample_id in frame.columns:
        report.sample_counts = {str(key): int(value) for key, value in frame[sample_id].fillna("<missing>").value_counts().items()}
    return report


def _validate_headers(frame: pd.DataFrame, raw_headers: list[str] | None, report: ValidationReport) -> None:
    """Append header-quality findings, including source duplicate names when known."""

    headers = raw_headers if raw_headers is not None else [str(column) for column in frame.columns]
    if any(not str(header).strip() for header in headers):
        report.add(IssueSeverity.WARNING, "blank_header", "One or more source columns have empty names.")
    duplicate_count = len(headers) - len(set(headers))
    if duplicate_count:
        report.add(
            IssueSeverity.WARNING,
            "duplicate_header",
            f"{duplicate_count} duplicated source column names found.",
        )


def _warn_constant_and_outliers(frame: pd.DataFrame, column: str, report: ValidationReport) -> None:
    """Append basic constant-column and robust outlier warnings for a numeric column."""

    values = frame[column].dropna()
    if values.empty:
        report.add(
            IssueSeverity.WARNING,
            "empty_numeric_column",
            f"Column '{column}' has no valid numeric values.",
            column,
        )
        return
    if values.nunique() == 1:
        report.add(IssueSeverity.WARNING, "constant_column", f"Column '{column}' is constant.", column)
        return
    first_quartile, third_quartile = values.quantile([0.25, 0.75])
    iqr = third_quartile - first_quartile
    if iqr > 0:
        outliers = ((values < first_quartile - 3 * iqr) | (values > third_quartile + 3 * iqr)).sum()
        if outliers:
            report.add(
                IssueSeverity.WARNING,
                "extreme_values",
                (f"Column '{column}' has {int(outliers)} robust extreme value(s); values were retained."),
                column,
            )
