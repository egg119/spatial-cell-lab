"""Shared filtering and input-resolution helpers for pure analyses."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from spatial_protein_app.models.dataset import SpatialDataset

SpatialInput = SpatialDataset | pd.DataFrame


def source_frame(data: SpatialInput) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return a defensive table copy and role mapping from either supported input type."""

    if isinstance(data, SpatialDataset):
        return data.frame.copy(), dict(data.field_mapping)
    return data.copy(), {}


def filter_frame(
    data: SpatialInput,
    *,
    sample_ids: Iterable[str] | None = None,
    cell_types: Iterable[str] | None = None,
    roi_ids: Iterable[str] | None = None,
    sample_column: str | None = None,
    cell_type_column: str | None = None,
    roi_column: str | None = None,
) -> pd.DataFrame:
    """Apply optional sample, type, and ROI filters without changing source data."""

    frame, mapping = source_frame(data)
    selections = (
        (sample_ids, sample_column or mapping.get("sample_id"), "sample"),
        (
            cell_types,
            cell_type_column or mapping.get("cell_type") or mapping.get("classification_raw"),
            "cell type",
        ),
        (roi_ids, roi_column or mapping.get("roi_id") or mapping.get("roi_type"), "ROI"),
    )
    for values, column, label in selections:
        if values is None:
            continue
        if column is None or column not in frame.columns:
            raise ValueError(f"Cannot filter by {label}: no mapped source column is available.")
        selected = {str(value) for value in values}
        frame = frame.loc[frame[column].astype(str).isin(selected)].copy()
    return frame
