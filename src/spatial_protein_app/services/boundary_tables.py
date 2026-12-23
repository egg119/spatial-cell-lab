"""Presentation-only projections of already computed tumor boundary statistics."""

from __future__ import annotations

import pandas as pd

from spatial_protein_app.models.tumor_boundary_results import TumorImmuneBoundaryResult

COUNTS_TABLE_TITLE = "肿瘤周边距离环带内免疫细胞数量统计表"


def immune_cell_counts_by_band(result: TumorImmuneBoundaryResult) -> pd.DataFrame:
    """Use captured band areas and exact counts, never re-bin/recompute geometry.

    Total cells in the existing statistics includes unselected types: deliberately
    sum only selected immune columns instead. ECM-specific counts are optional
    and are not invented from cell-to-ECM distances.
    """
    source = result.statistics
    table = source[["Distance band", "Band area (mm²)"]].rename(columns={
        "Distance band": "距离环带 (µm)", "Band area (mm²)": "环带面积 (mm²)",
    }).copy()
    columns = []
    for population in result.parameters["selected_populations"]:
        column = f"{population} 数量（个）"
        table[column] = source[f"{population} count"].astype("int64")
        columns.append(column)
    table["环带内所选免疫细胞总数量（个）"] = table[columns].sum(axis=1).astype("int64")
    return table
