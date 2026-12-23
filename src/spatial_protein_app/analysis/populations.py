"""Source-independent phenotype discovery and population selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from spatial_protein_app.models.column_roles import ColumnRole
from spatial_protein_app.models.dataset import SpatialDataset


@dataclass(frozen=True, slots=True)
class PopulationDefinition:
    """A categorical population, or all cells when column/value are absent."""

    column: str | None = None
    value: Any = None

    @property
    def label(self) -> str:
        """Return an explicit direction-safe display label."""

        if self.column is None:
            return "All cells"
        return f"{self.column} = {self.value}"


def phenotype_columns(dataset: SpatialDataset, *, max_categories: int = 200) -> list[str]:
    """Return plausible categorical columns without hard-coding a particular CSV schema."""

    frame = dataset.frame
    candidates: list[str] = []
    excluded_roles = {ColumnRole.X, ColumnRole.Y, ColumnRole.Z, ColumnRole.CELL_ID, ColumnRole.EXPRESSION, ColumnRole.MORPHOLOGY}
    usable = {str(c) for c in frame.columns if frame[c].notna().any() and dataset.column_roles.get(str(c)) not in excluded_roles}
    preferred = dataset.field_mapping.get("classification_raw")
    if preferred is not None and preferred in usable:
        candidates.append(preferred)
    for column in frame.columns:
        name = str(column)
        if name in usable and name not in candidates and name.casefold().replace("_", "").replace(" ", "") in {
            "celltype", "phenotype", "class", "classification",
        }:
            candidates.append(name)
    for column in frame.columns:
        name = str(column)
        if name in usable and name.startswith("cluster_kmeans_") and name not in candidates:
            candidates.append(name)
    for column in frame.columns:
        name = str(column)
        if name in candidates or name not in usable:
            continue
        series = frame[column]
        unique_count = int(series.nunique(dropna=True))
        if not 1 <= unique_count <= max_categories:
            continue
        if (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_integer_dtype(series)
        ):
            candidates.append(name)
    return candidates


def population_values(frame: pd.DataFrame, column: str) -> list[Any]:
    """Return stable categorical values for a phenotype selector."""

    if column not in frame.columns:
        raise ValueError(f"Phenotype source column does not exist: {column}")
    values = frame[column].dropna().unique().tolist()
    return sorted(values, key=lambda value: (str(type(value)), str(value)))


def population_mask(frame: pd.DataFrame, population: PopulationDefinition) -> pd.Series:
    """Return a boolean mask for all cells or one selected categorical value."""

    if population.column is None:
        return pd.Series(True, index=frame.index, dtype=bool)
    if population.column not in frame.columns:
        raise ValueError(f"Phenotype source column does not exist: {population.column}")
    return frame[population.column].eq(population.value).fillna(False)
