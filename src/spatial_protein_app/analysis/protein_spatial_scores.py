"""Lightweight percentile-derived scores: no cells, grids or neighbor queries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spatial_protein_app.models.protein_coenrichment_results import (
    MultiProteinSpatialScoreResult,
    ProteinNeighborhoodCoenrichmentResult,
)


def compute_multi_protein_spatial_scores(
    result: ProteinNeighborhoodCoenrichmentResult,
    proteins: tuple[str, ...],
    percentile_threshold: float = .75,
) -> MultiProteinSpatialScoreResult:
    """Rank each protein independently, then count high proteins with a fixed denominator."""
    if len(proteins) < 2 or len(set(proteins)) != len(proteins):
        raise ValueError("Please select at least two proteins for multi-protein co-enrichment mapping (no duplicates).")
    available = result.parameters["selected_protein_columns"]
    if any(p not in available or p not in result.neighborhood_abundance_table for p in proteins):
        raise ValueError("Spatial mapping can only use proteins from the completed analysis.")
    if not np.isfinite(percentile_threshold) or not .5 <= percentile_threshold < 1:
        raise ValueError("Enrichment percentile threshold must be at least 50% and less than 100%.")
    abundance = result.neighborhood_abundance_table
    identity = [c for c in ("NeighborhoodID", "Sample", "Center_X_um", "Center_Y_um", "n_cells") if c in abundance]
    table = abundance[identity].copy()
    values = abundance[list(proteins)].apply(pd.to_numeric, errors="coerce")
    values = values.where(np.isfinite(values))
    percentiles = values.rank(method="average", pct=True)
    constant = {p: bool(values[p].nunique() == 1) for p in proteins}
    warnings = [f"Protein {p} has constant neighborhood abundance and provides no spatial ranking information."
                for p in proteins if constant[p]]
    if any(p.removeprefix("CellMean_").upper() == "VIMENTIN" for p in proteins):
        warnings.append("If VIMENTIN also defined the stromal proxy ROI, its score is conditional on that selection.")
    high = percentiles.ge(percentile_threshold)
    for p in proteins:
        if constant[p]:
            high[p] = False
        table[f"{p} abundance"] = values[p]
        table[f"{p} percentile"] = percentiles[p]
        table[f"{p} enriched"] = high[p].astype("boolean").where(values[p].notna())
    valid = values.notna().all(axis=1)
    n = int(valid.sum())
    if n < 2:
        raise ValueError("At least two neighborhoods with finite values for every selected protein are required for Spatial Map.")
    if n < 4:
        warnings.append("Too few valid neighborhoods for stable percentile-based spatial mapping.")
    table["Enriched protein count"] = high.sum(axis=1).where(valid)
    table["Selected protein count"] = len(proteins)
    table["Co-enrichment score"] = table["Enriched protein count"] / len(proteins)
    scores = table["Co-enrichment score"]
    fully = int(scores.eq(1).sum())
    parameters = dict(result.parameters) | {
        "spatial_map": "multi_protein_neighborhood_coenrichment",
        "abundance_method": "median", "available_proteins": list(available),
        "spatial_map_selected_proteins": list(proteins), "percentile_method": "rank_average_pct",
        "percentile_threshold": percentile_threshold, "threshold_comparison": ">=",
        "score_definition": "enriched_selected_protein_count / selected_protein_count",
        "spatial_map_metric": "fraction of selected proteins with abundance percentile >= threshold (not correlation)",
        "invalid_neighborhood_policy": "any selected protein non-finite: score NaN; fixed denominator; exclude from map and summary",
        "valid_score_neighborhood_count": n, "invalid_score_neighborhood_count": int((~valid).sum()),
        "constant_abundance": constant, "constant_protein_policy": "enriched flag False; retain in denominator",
        "fully_coenriched_neighborhood_count": fully, "fully_coenriched_fraction": fully / n,
        "mean_coenrichment_score": float(scores.mean()), "voronoi_used": False,
        "percentile_distribution": "each protein separately over all finite abundances in the completed result",
    }
    return MultiProteinSpatialScoreResult(table, parameters, warnings)
