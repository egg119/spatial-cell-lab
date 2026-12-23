"""Display projection of independent nearest Results, never pooled statistics."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from spatial_protein_app.models.spatial_results import NearestNeighborResult
from spatial_protein_app.services.export_artifact_providers import nearest_export_artifacts
from spatial_protein_app.visualization.spatial_proximity_plots import build_nearest_connections_plot


def nearest_selection_map(results: tuple[NearestNeighborResult, ...]):
    """One map of all captured A→B endpoints; no distance search or new mean.

    The temporary view is not published as a scientific Result and its pooled
    tables are never exported. Each original Result remains authoritative.
    """
    if not results:
        raise ValueError("No nearest selection results.")
    context = results[0].context_cells.copy(deep=True)
    source_keys = pd.concat([part.context_cells.loc[part.context_cells.is_source, ["sample_id", "row_key"]]
                            for part in results], ignore_index=True)
    context["is_source"] = pd.MultiIndex.from_frame(context[["sample_id", "row_key"]]).isin(
        pd.MultiIndex.from_frame(source_keys))
    parameters = dict(results[0].parameters)
    parameters["source_population"] = " / ".join(str(part.parameters["source_population"]) for part in results)
    view = replace(results[0], parameters=parameters, context_cells=context,
        pair_coordinates=pd.concat([part.pair_coordinates for part in results], ignore_index=True),
        table=pd.concat([part.table for part in results], ignore_index=True))
    return build_nearest_connections_plot(view)


def nearest_selection_map_artifacts(results: tuple[NearestNeighborResult, ...]):
    """Only add the combined figure; retain per-A raw tables and parameters."""
    artifacts = nearest_export_artifacts(results[0], {"nearest_selection_connections": nearest_selection_map(results)})
    return [artifact for artifact in artifacts if artifact.extension in {".png", ".svg"}]
