"""Conservative, source-agnostic column-role and unit suggestions."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import pandas as pd

from spatial_protein_app.models.column_roles import ColumnRole


@dataclass(frozen=True, slots=True)
class SchemaDetection:
    """Editable semantic-role suggestions derived from headers and preview dtypes."""

    field_mapping: dict[str, str]
    expression_columns: dict[str, str]
    morphology_columns: list[str]
    coordinate_unit: str
    column_roles: dict[str, ColumnRole]


ROLE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "x": ("positionx", "x", "xum", "centroidx", "centroidxum", "xcoordinate", "xcoord"),
    "y": ("positiony", "y", "yum", "centroidy", "centroidyum", "ycoordinate", "ycoord"),
    "z": ("positionz", "z", "zum", "centroidz", "centroidzum", "zcoordinate", "zcoord"),
    "cell_id": ("chid", "cellid", "objectid", "id"),
    "sample_id": ("sampleid", "sample", "image"),
    "classification_raw": ("celltype", "phenotype", "class", "classification", "classifier"),
    "roi_type": ("roiid", "roi", "regionid", "region"),
}

MORPHOLOGY_NAMES = {
    "sphericity",
    "volume",
    "area",
    "perimeter",
    "circularity",
    "eccentricity",
    "maxcaliper",
    "mincaliper",
    "majoraxislength",
    "minoraxislength",
    "equivalentdiameter",
    "cellarea",
    "nucleusarea",
    "nucleusperimeter",
    "nucleuscircularity",
    "nucleuseccentricity",
    "nucleusmaxcaliper",
    "nucleusmincaliper",
}

NON_EXPRESSION_METADATA_NAMES = {
    "parent",
    "parentid",
    "objecttype",
    "name",
    "xpx",
    "ypx",
    "zpx",
    "metacluster",
    "cluster",
    "class",
}


def normalize_header(value: object) -> str:
    """Normalize case, spacing, separators, and common micro symbols for matching."""

    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = text.replace("μ", "u").replace("µ", "u")
    return re.sub(r"[^a-z0-9]+", "", text)


def detect_schema(headers: list[str], preview_frame: pd.DataFrame) -> SchemaDetection:
    """Suggest roles while keeping numeric dtype separate from biological meaning."""

    normalized: dict[str, str] = {}
    for header in headers:
        normalized.setdefault(normalize_header(header), header)

    fields: dict[str, str] = {}
    for role, candidates in ROLE_CANDIDATES.items():
        for candidate in candidates:
            if candidate in normalized:
                fields[role] = normalized[candidate]
                break

    excluded = set(fields.values())
    morphology = [header for header in headers if normalize_header(header) in MORPHOLOGY_NAMES and header not in excluded]
    excluded.update(morphology)
    expression: dict[str, str] = {}
    for header in headers:
        if (
            header in excluded
            or header not in preview_frame.columns
            or normalize_header(header) in NON_EXPRESSION_METADATA_NAMES
        ):
            continue
        if pd.api.types.is_numeric_dtype(preview_frame[header]) and preview_frame[header].notna().any():
            expression[header] = header

    roles = {header: ColumnRole.OTHER for header in headers}
    field_roles = {
        "x": ColumnRole.X,
        "y": ColumnRole.Y,
        "z": ColumnRole.Z,
        "cell_id": ColumnRole.CELL_ID,
        "sample_id": ColumnRole.SAMPLE_ID,
        "classification_raw": ColumnRole.CLASSIFICATION,
        "roi_type": ColumnRole.ROI,
    }
    for role, header in fields.items():
        roles[header] = field_roles.get(role, ColumnRole.OTHER)
    for header in morphology:
        roles[header] = ColumnRole.MORPHOLOGY
    for header in expression.values():
        roles[header] = ColumnRole.EXPRESSION

    coordinate_headers = [fields[role] for role in ("x", "y", "z") if role in fields]
    unit = "µm" if coordinate_headers and all(_explicit_micrometre_header(header) for header in coordinate_headers[:2]) else "unknown"
    return SchemaDetection(fields, expression, morphology, unit, roles)


def build_column_roles(
    headers: list[str],
    field_mapping: dict[str, str],
    expression_columns: dict[str, str],
    morphology_columns: list[str],
) -> dict[str, ColumnRole]:
    """Build final roles from user-confirmed selections rather than storage dtypes."""

    roles = {header: ColumnRole.OTHER for header in headers}
    mapped_roles = {
        "x": ColumnRole.X,
        "y": ColumnRole.Y,
        "z": ColumnRole.Z,
        "cell_id": ColumnRole.CELL_ID,
        "sample_id": ColumnRole.SAMPLE_ID,
        "classification_raw": ColumnRole.CLASSIFICATION,
        "roi_type": ColumnRole.ROI,
        "roi_id": ColumnRole.ROI,
    }
    for role, column in field_mapping.items():
        if column in roles:
            roles[column] = mapped_roles.get(role, ColumnRole.OTHER)
    for column in morphology_columns:
        if column in roles:
            roles[column] = ColumnRole.MORPHOLOGY
    for column in expression_columns.values():
        if column in roles:
            roles[column] = ColumnRole.EXPRESSION
    return roles


def _explicit_micrometre_header(header: str) -> bool:
    text = unicodedata.normalize("NFKC", header).casefold()
    if "μm" in text or "µm" in text:
        return True
    compact = normalize_header(header)
    return compact.endswith("um")
