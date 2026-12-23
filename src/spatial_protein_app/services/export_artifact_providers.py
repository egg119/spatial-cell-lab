"""Artifact providers for every currently exportable analysis result."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import pandas as pd
from matplotlib.figure import Figure

from spatial_protein_app.analysis.cell_connections import iter_hop_tables
from spatial_protein_app.analysis.clustering import KMeansResult
from spatial_protein_app.analysis.heatmap import GridAggregationResult
from spatial_protein_app.models.cell_connection_results import CellConnectionResult
from spatial_protein_app.models.colocalization_results import (
    ColocalizationResult,
    NeighborhoodCorrelationMatrixResult,
)
from spatial_protein_app.models.cpcf_results import CPCFResult
from spatial_protein_app.models.density_results import CellDensityResult
from spatial_protein_app.models.export_artifact import ExportArtifact, ExportCategory
from spatial_protein_app.models.grid_cooccurrence_results import GridCooccurrenceResult
from spatial_protein_app.models.interaction_network_results import InteractionNetworkResult
from spatial_protein_app.models.kernel_density_results import KernelDensityResult
from spatial_protein_app.models.local_association_results import LocalAssociationResult
from spatial_protein_app.models.neighborhood_interaction_results import NeighborhoodInteractionResult
from spatial_protein_app.models.neighborhood_results import NeighborhoodResult
from spatial_protein_app.models.point_pattern_results import PointPatternResult
from spatial_protein_app.models.protein_coenrichment_results import ProteinNeighborhoodCoenrichmentResult
from spatial_protein_app.models.spatial_colocalization_results import SpatialColocalizationIndexResult
from spatial_protein_app.models.spatial_results import NearestNeighborResult
from spatial_protein_app.models.tumor_boundary_results import TumorImmuneBoundaryResult
from spatial_protein_app.services.export_service import parameters_frame, safe_filename_component, write_parameters_json


def protein_coenrichment_export_artifacts(
    result: ProteinNeighborhoodCoenrichmentResult, figure: Figure, spatial_figure: Figure | None = None,
) -> list[ExportArtifact]:
    """Independent, selective protein matrix, pairs, abundance, figure and metadata."""
    figure = _snapshot_figure(figure)
    spatial = result.spatial_score
    spatial_artifacts = []
    if spatial is not None:
        spatial_artifacts.append(
            _csv("protein_spatial_scores_csv", "Neighborhood Multi-Protein Score", "_spatial_scores", spatial.score_table)
        )
        if spatial_figure is not None:
            spatial_artifacts.extend(
                _figure_pair("protein_spatial_map", "Multi-Protein Spatial Map", "_spatial_map", spatial_figure, png_default=True)
            )
    return [
        _csv("protein_matrix_csv", "Protein Correlation Matrix", "_protein_matrix", result.correlation_matrix, include_index=True),
        _csv("protein_pairs_csv", "Protein Pair Statistics", "_protein_pairs", result.pair_statistics_table),
        _csv("protein_abundance_csv", "Neighborhood Abundance", "_protein_abundance", result.neighborhood_abundance_table),
        *_figure_pair("protein_coenrichment", "Protein Co-enrichment Heatmap", "_protein_coenrichment", figure, png_default=True),
        *spatial_artifacts,
        _json("parameters_json", (spatial.parameters if spatial else result.parameters)
              | {"warnings": result.warnings + (spatial.warnings if spatial else [])}, default=True),
    ]


def expression_export_artifacts(
    grid: GridAggregationResult | None,
    figure: Figure,
    parameters: dict[str, Any],
    *,
    smoothed_grid: GridAggregationResult | None = None,
) -> list[ExportArtifact]:
    """Describe independently selectable protein-expression outputs."""
    figure = _snapshot_figure(figure)

    artifacts = [
        *_figure_pair("expression", "Protein expression map", "_expression", figure, png_default=True),
        _json("parameters_json", parameters, default=True),
    ]
    if grid is not None:
        artifacts.insert(0, _csv("grid_csv", "Heatmap grid", "_grid", grid.table))
    if smoothed_grid is not None:
        artifacts.insert(1, _csv("smoothed_grid_csv", "Smoothed heatmap grid", "_smoothed_grid", smoothed_grid.table))
    return artifacts


def kmeans_export_artifacts(
    result: KMeansResult,
    *,
    cluster_figure: Figure | None,
    heatmap_figure: Figure | None,
) -> list[ExportArtifact]:
    """Describe K-means workbooks, figures, and metadata."""
    parameters = deepcopy(result.parameters)
    cluster_figure = _snapshot_figure(cluster_figure) if cluster_figure is not None else None
    heatmap_figure = _snapshot_figure(heatmap_figure) if heatmap_figure is not None else None

    def data_workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            result.labeled_frame.to_excel(writer, sheet_name="data_with_results", index=False)

    def selected_cell_data(path: Path) -> None:
        spatial = parameters.get("export_spatial_columns", [])
        markers = parameters.get("marker_feature_columns", [])
        spatial_columns = spatial if isinstance(spatial, list) else []
        marker_columns = markers if isinstance(markers, list) else []
        requested = [
            parameters.get("cell_id_column"),
            *spatial_columns,
            *marker_columns,
            result.result_column,
        ]
        columns = list(dict.fromkeys(str(column) for column in requested if column and str(column) in result.labeled_frame.columns))
        result.labeled_frame.loc[:, columns].to_excel(path, sheet_name="kmeans_cell_results", index=False)

    def summary_workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            result.summary.summary.to_excel(writer, sheet_name="summary", index=False)
            result.summary.centers.to_excel(writer, sheet_name="centers", index=False)
            parameters_frame(parameters).to_excel(writer, sheet_name="parameters", index=False)
            result.summary.feature_matrix.to_excel(writer, sheet_name="cluster_feature_mean")

    artifacts = [
        _artifact("data_workbook", "Data with cluster labels", ExportCategory.DATA, ".xlsx", "_data_with_results", data_workbook, True),
        _artifact(
            "selected_cell_data",
            "K-means cell ID, coordinates, selected markers, and cluster",
            ExportCategory.DATA,
            ".xlsx",
            "_kmeans_cell_results",
            selected_cell_data,
            True,
        ),
        _artifact("summary_workbook", "Cluster summary workbook", ExportCategory.DATA, ".xlsx", "_cluster_summary", summary_workbook, True),
        _json("parameters_json", parameters, default=True),
    ]
    if cluster_figure is not None:
        artifacts.extend(
            _figure_pair(
                "spatial_clusters",
                "K-means spatial clusters",
                "_spatial_clusters",
                cluster_figure,
                png_default=True,
            )
        )
    if heatmap_figure is not None:
        artifacts.extend(
            _figure_pair(
                "cluster_features",
                "Cluster × feature heatmap",
                "_cluster_features",
                heatmap_figure,
                png_default=True,
            )
        )
    return artifacts


def nearest_export_artifacts(result: NearestNeighborResult, figures: dict[str, Figure]) -> list[ExportArtifact]:
    """Describe nearest-neighbor tables, workbook, plots, and metadata."""
    parameters = deepcopy(result.parameters)

    def workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            result.table.to_excel(writer, sheet_name="nearest_distances", index=False)
            result.summary.to_excel(writer, sheet_name="statistics", index=False)
            parameters_frame(parameters).to_excel(writer, sheet_name="parameters", index=False)
            if not result.sample_summary.empty:
                result.sample_summary.to_excel(writer, sheet_name="sample_summary", index=False)
                result.pair_coordinates.to_excel(writer, sheet_name="nearest_pair_coordinates", index=False)

    artifacts = [
        _artifact("workbook", "Excel workbook", ExportCategory.DATA, ".xlsx", "_results", workbook, True),
        _csv("nearest_csv", "Nearest distances", "_nearest_distances", result.table),
        _json("parameters_json", parameters | {"warnings": result.warnings}, default=True),
    ]
    if not result.sample_summary.empty:
        artifacts.extend([
            _csv("sample_summary_csv", "A/B full-data sample summary", "_sample_summary", result.sample_summary),
            _csv("pair_coordinates_csv", "Exact nearest pair row identities and XY", "_pair_coordinates", result.pair_coordinates),
        ])
    for name, figure in figures.items():
        legacy = name in {"distribution", "spatial_map"} and "nearest_connections" in figures
        label = {"distribution": "Legacy count histogram and boxplot", "spatial_map": "Legacy distance-coloured map",
                 "nearest_connections": "Current A to nearest B connections",
                 "nearest_density": "Current nearest-distance density"}.get(name, name)
        artifacts.extend(_figure_pair(name, label, f"_{name}", figure, png_default=not legacy))
    return artifacts


def cell_density_export_artifacts(
    result: CellDensityResult,
    figures: dict[str, Figure],
) -> list[ExportArtifact]:
    """Describe cell-density tables, raw grids, figures, and metadata."""
    parameters = deepcopy(result.parameters)

    combined_grid = pd.concat([grid.table for grid in result.grids.values()], ignore_index=True)

    def workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            result.table.to_excel(writer, sheet_name="cell_density", index=False)
            result.statistics.to_excel(writer, sheet_name="statistics", index=False)
            combined_grid.to_excel(writer, sheet_name="raw_density_grid", index=False)
            parameters_frame(parameters).to_excel(writer, sheet_name="parameters", index=False)

    artifacts = [
        _artifact("workbook", "Excel workbook", ExportCategory.DATA, ".xlsx", "_results", workbook, True),
        _csv("cells_csv", "Cell density table", "_density_table", result.table),
        _csv("statistics_csv", "Density statistics", "_statistics", result.statistics),
    ]
    used_sample_names: set[str] = set()
    for sample, grid in result.grids.items():
        safe_sample = safe_filename_component(str(sample))
        base_name = safe_sample
        number = 2
        while safe_sample in used_sample_names:
            safe_sample = f"{base_name}_{number}"
            number += 1
        used_sample_names.add(safe_sample)
        artifacts.append(_csv(f"raw_grid_{safe_sample}_csv", f"Raw density grid — {sample}", f"_{safe_sample}_raw_grid", grid.table))
    artifacts.extend(_figure_artifacts(figures, default_png=True))
    artifacts.append(_json("parameters_json", parameters | {"warnings": result.warnings}, default=True))
    return artifacts


def kernel_density_export_artifacts(result: KernelDensityResult, figures: dict[str, Figure]) -> list[ExportArtifact]:
    """Freeze independent KDE data, actual display scales and all-type figure."""
    figure = figures["kde_density"]
    parameters = deepcopy(result.parameters)
    parameters["plot_style"] = deepcopy(figure.__dict__["_spatial_plot_style"])
    return [*_figure_pair("kde_density", "Per-type Gaussian KDE density", "_kde_density", _snapshot_figure(figure), png_default=True),
        _csv("kde_grid_csv", "KDE intensity grid", "_kde_grid", result.table.copy(deep=True)),
        _csv("kde_statistics_csv", "KDE type counts and intensity ranges", "_kde_statistics", result.statistics.copy(deep=True)),
        _json("parameters_json", parameters | {"warnings": list(result.warnings)}, default=True)]


def neighborhood_export_artifacts(result: NeighborhoodResult, figures: dict[str, Figure]) -> list[ExportArtifact]:
    """Describe neighborhood table, workbook, figures, and metadata."""

    def workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            result.table.to_excel(writer, sheet_name="neighborhoods", index=False)
            parameters_frame(result.parameters).to_excel(writer, sheet_name="parameters", index=False)

    artifacts = [
        _artifact("workbook", "Excel workbook", ExportCategory.DATA, ".xlsx", "_results", workbook, True),
        _csv("neighborhood_csv", "Neighborhood table", "_neighborhood_table", result.table),
        *_figure_artifacts(figures, default_png=True),
        _json(
            "parameters_json",
            result.parameters | {"population_columns": result.population_columns, "warnings": result.warnings},
            default=True,
        ),
    ]
    return artifacts


def colocalization_export_artifacts(
    result: ColocalizationResult,
    *,
    correlation_matrix: NeighborhoodCorrelationMatrixResult | None,
    figures: dict[str, Figure],
) -> list[ExportArtifact]:
    """Describe explicit directional colocalization outputs."""
    parameters = deepcopy(result.parameters)

    nearest = pd.concat(
        (result.nearest_a_to_b.assign(direction="A_to_B"), result.nearest_b_to_a.assign(direction="B_to_A")),
        ignore_index=True,
    )
    neighbors = pd.concat((result.neighbors_a_to_b, result.neighbors_b_to_a), ignore_index=True)

    def workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            result.overview.to_excel(writer, sheet_name="summary", index=False)
            nearest.to_excel(writer, sheet_name="nearest_distances", index=False)
            neighbors.to_excel(writer, sheet_name="neighbor_counts", index=False)
            result.grid_neighborhoods.to_excel(writer, sheet_name="grid_neighborhoods", index=False)
            if correlation_matrix is not None:
                correlation_matrix.correlations.to_excel(writer, sheet_name="correlation_matrix")
                correlation_matrix.p_values.to_excel(writer, sheet_name="correlation_p_values")
            parameters_frame(parameters).to_excel(writer, sheet_name="parameters", index=False)

    payload: dict[str, Any] = parameters | {"warnings": result.warnings, "pearson": asdict(result.correlation)}
    if correlation_matrix is not None:
        payload["correlation_matrix_parameters"] = correlation_matrix.parameters
    artifacts = [
        _artifact("workbook", "Excel workbook", ExportCategory.DATA, ".xlsx", "_results", workbook, True),
        _csv("summary_csv", "Colocalization summary", "_summary", result.overview),
        _csv("nearest_distances_csv", "Directional nearest distances", "_nearest_distances", nearest),
        _csv("neighbor_counts_csv", "Directional neighbor counts", "_neighbor_counts", neighbors),
        _csv("grid_neighborhoods_csv", "Grid neighborhoods", "_grid_neighborhoods", result.grid_neighborhoods),
    ]
    if correlation_matrix is not None:
        artifacts.append(
            _csv(
                "correlation_matrix_csv",
                "Pearson correlation matrix",
                "_correlation_matrix",
                correlation_matrix.correlations,
                include_index=True,
            )
        )
    artifacts.extend(_figure_artifacts(figures, default_png=True))
    artifacts.append(_json("parameters_json", payload, default=True))
    return artifacts


def cpcf_export_artifacts(result: CPCFResult, figures: dict[str, Figure]) -> list[ExportArtifact]:
    """Full n² figure and traceable tables; partial figures are rejected."""
    figure = figures.get("cpcf_pairwise")
    if figure is None or getattr(figure, "_spatial_plot_style", {}).get("pair_indices") != result.pairs.pair_index.tolist():
        raise ValueError("CPCF export requires the complete pairwise figure.")
    snapshot = deepcopy(result)
    frozen = {key: _snapshot_figure(figure) for key, figure in figures.items()}
    return [
        _csv("cpcf_curves_csv", "All CPCF pairs / radii / g / denominators / N/A reasons", "_cpcf_curves", snapshot.curves),
        _csv("cpcf_pairs_csv", "Ordered source→target pair identities including Self", "_cpcf_pairs", snapshot.pairs),
        _csv("cpcf_cells_csv", "All selected cell identities in W", "_cpcf_cells", snapshot.cells),
        *_figure_artifacts(frozen, default_png=True),
        _json("parameters_json", snapshot.parameters | {"warnings": snapshot.warnings,
            "plot_styles": {key: deepcopy(getattr(fig, "_spatial_plot_style", {})) for key, fig in frozen.items()}}, default=True),
    ]


def local_association_export_artifacts(result: LocalAssociationResult, figures: dict[str, Figure]) -> list[ExportArtifact]:
    """Independent B artifacts; no K/L, Pearson or grid-Z IDs are reinterpreted."""
    snapshot = deepcopy(result)
    frozen_figures = {key: _snapshot_figure(figure) for key, figure in figures.items()}
    plot_styles = {key: deepcopy(getattr(figure, "_spatial_plot_style", {})) for key, figure in frozen_figures.items()}
    return [
        _csv("local_association_grid_csv", "All grid centers / O / E / T / support / NaN reasons", "_local_grid", snapshot.grid),
        _csv("local_association_cells_csv", "Selected cell identities and component ownership", "_local_cells", snapshot.cells),
        _csv("local_association_pairs_csv", "Unique visible pairs; indices refer to cell_index in cells CSV",
             "_local_pairs", snapshot.pairs),
        _csv("local_association_components_csv", "Component counts and finite-margin label probabilities",
             "_local_components", snapshot.components),
        *_figure_artifacts(frozen_figures, default_png=True),
        _json("parameters_json", snapshot.parameters | {"warnings": snapshot.warnings, "plot_styles": plot_styles}, default=True),
    ]


def grid_cooccurrence_export_artifacts(result: GridCooccurrenceResult, figures: dict[str, Figure]) -> list[ExportArtifact]:
    """M5A-only IDs, immutable export snapshots, never replacing old Pearson outputs."""
    snapshot = deepcopy(result)
    frozen_figures = {key: _snapshot_figure(figure) for key, figure in figures.items()}
    return [
        _csv("grid_cooccurrence_counts_csv", "Grid counts and clipped areas", "_grid_counts", snapshot.grids),
        _csv("grid_cooccurrence_pairs_csv", "Observed pairs / exact null moments / Z", "_cooccurrence_pairs", snapshot.pairs),
        _csv("grid_cooccurrence_matrix_csv", "Symmetric cooccurrence Z matrix", "_cooccurrence_z", snapshot.z_matrix, include_index=True),
        _csv("grid_cooccurrence_cells_csv", "In-window selected cell identities and grid ownership", "_grid_cells", snapshot.cells),
        *_figure_artifacts(frozen_figures, default_png=True),
        _json("parameters_json", snapshot.parameters | {"warnings": snapshot.warnings}, default=True),
    ]


def cell_connection_export_artifacts(result: CellConnectionResult, figures: dict[str, Figure]) -> list[ExportArtifact]:
    """Independent M3 artifacts; old 5.3 artifact IDs and producers are untouched.

    Large per-cell hop CSVs stream bounded chunks. The workbook contains degree
    and grouped summaries, not an unbounded Excel expansion of all hop rows.
    """
    snapshot = deepcopy(result)

    def long_csv(path: Path, *, direct: bool = False) -> None:
        first = True
        for frame in iter_hop_tables(snapshot, direct_only=direct):
            frame.to_csv(path, index=False, encoding="utf-8-sig" if first else "utf-8",
                         mode="w" if first else "a", header=first)
            first = False
        if first:
            pd.DataFrame(columns=["node_id", "row_key", "sample_id", "cell_id", "center_type", "hop", "mode",
                "neighbor_type", "count", "denominator", "proportion", "graph_fingerprint", "hop_fingerprint"]).to_csv(
                    path, index=False, encoding="utf-8-sig")

    def direct_csv(path: Path) -> None:
        long_csv(path, direct=True)

    def workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            snapshot.degree_table.to_excel(writer, sheet_name="per_cell_degree", index=False)
            snapshot.degree_summary.to_excel(writer, sheet_name="degree_summary", index=False)
            snapshot.contact_summary.to_excel(writer, sheet_name="contact_Q_and_P", index=False)
            snapshot.hop_summary.to_excel(writer, sheet_name="hop_summary", index=False)
            parameters_frame(snapshot.parameters).to_excel(writer, sheet_name="parameters", index=False)

    return [
        _csv("connection_nodes_csv", "Graph nodes (all participating cells)", "_graph_nodes", snapshot.graph.nodes),
        _csv("connection_edges_csv", "Unique undirected edges and physical lengths", "_graph_edges", snapshot.graph.edges),
        _csv("connection_degree_csv", "Per-center degree including isolated cells", "_cell_degree", snapshot.degree_table),
        _csv("connection_degree_summary_csv", "Degree summary by Sample / CellType", "_degree_summary", snapshot.degree_summary),
        _csv("connection_composition_csv", "Mean-cell Q, pooled P and effective denominators", "_contact_composition",
             snapshot.contact_summary),
        _csv("connection_hop_summary_csv", "Exact / cumulative hop summary", "_hop_summary", snapshot.hop_summary),
        _artifact("connection_contact_counts_csv", "Per-center direct counts and proportions", ExportCategory.DATA,
                  ".csv", "_direct_contacts", direct_csv, False),
        _artifact("connection_hop_csv", "Per-center per-hop counts, proportions and denominators", ExportCategory.DATA,
                  ".csv", "_hop_cells", long_csv, False),
        _artifact("connection_workbook", "Connections workbook (degree and grouped summaries)", ExportCategory.DATA,
                  ".xlsx", "_connections", workbook, True),
        *_figure_artifacts(figures, default_png=True),
        _json("parameters_json", snapshot.parameters | {"warnings": snapshot.warnings}, default=True),
    ]


def point_pattern_export_artifacts(result: PointPatternResult, figures: dict[str, Figure]) -> list[ExportArtifact]:
    """Describe point-pattern workbook, statistics, figures, and metadata."""
    parameters = deepcopy(result.parameters)

    def workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            result.summary.to_excel(writer, sheet_name="Summary", index=False)
            result.statistics.to_excel(writer, sheet_name="Ripley statistics", index=False)
            parameters_frame(parameters).to_excel(writer, sheet_name="Parameters", index=False)
            if not result.window_statistics.empty:
                result.window_statistics.to_excel(writer, sheet_name="Common window K", index=False)

    figure_artifacts = []
    window_mode = not result.window_statistics.empty
    for name, figure in figures.items():
        legacy = (window_mode and name in {"spatial_map", "ripley_k", "ripley_l"}) or (
            name == "ripley_l" and "ripley_k" in figures
        )
        if window_mode:
            display_name = {
                "spatial_map": "Legacy A-only spatial map (full Sample, not W)",
                "ripley_k": "Legacy A-self K (selected-cell bbox, original radius grid)",
                "ripley_l": "Legacy A-self L(r) and L(r)-r (unchanged)",
                "spatial_radius_map": "Current A/B spatial map and search radius (common W)",
                "ripley_k_window": "Current Self/Cross K (common W)",
            }.get(name, name.replace("_", " ").title())
        else:
            display_name = "Legacy L(r) and L(r)-r (unchanged)" if legacy else name.replace("_", " ").title()
        figure_artifacts.extend(_figure_pair(name, display_name, f"_{name}", figure, png_default=not legacy))
    window_artifacts = []
    if window_mode:
        window_artifacts = [
            _artifact("window_statistics_csv", "Current common-window Self/Cross K statistics (.csv)",
                      ExportCategory.DATA, ".csv", "_window_statistics",
                      lambda path: result.window_statistics.to_csv(path, index=False, float_format="%.17g"), True),
            _csv("window_cells_csv", "Cells in W with A/B row memberships", "_window_cells", result.window_cells),
        ]
    return [
        _artifact("workbook", "Excel workbook", ExportCategory.DATA, ".xlsx", "_results", workbook, True),
        _csv("statistics_csv", "Legacy A-self statistics (original bbox/grid)" if window_mode else "Ripley statistics",
             "_statistics", result.statistics),
        *window_artifacts,
        *figure_artifacts,
        _json("parameters_json", parameters | {"warnings": result.warnings}, default=True),
    ]


def tumor_boundary_export_artifacts(
    result: TumorImmuneBoundaryResult,
    figures: dict[str, Figure],
) -> list[ExportArtifact]:
    """Describe selectable tumor-boundary statistics, plots, and metadata."""

    from spatial_protein_app.services.boundary_tables import immune_cell_counts_by_band

    return [
        _csv("immune_cell_counts_by_band_csv", "免疫细胞数量统计表 CSV", "_immune_cell_counts_by_band",
             immune_cell_counts_by_band(result), default=True),
        _csv("statistics_csv", "Distance-band statistics", "_statistics", result.statistics),
        _csv("summary_csv", "Observed extent summary", "_summary", result.summary),
        *([_csv(
            "immune_ecm_distances_csv",
            "Immune-to-ECM per-cell distances",
            "_immune_to_ecm_distances",
            result.ecm_distances,
        )] if result.parameters.get("ecm_available", True) else []),
        *_figure_artifacts(figures, default_png=True),
        _json("parameters_json", result.parameters | {"warnings": result.warnings}, default=True),
    ]


def spatial_colocalization_export_artifacts(
    result: SpatialColocalizationIndexResult,
    figures: dict[str, Figure],
) -> list[ExportArtifact]:
    """Describe directional enrichment tables, Voronoi map, heatmap, and metadata."""

    map_figure = figures.get("neighborhood_map")
    display_metadata = {"neighborhood_map_display": map_figure.get_label()} if map_figure is not None else {}
    return [
        _csv(
            "enrichment_matrix_csv",
            "Neighborhood enrichment matrix",
            "_enrichment_matrix",
            result.enrichment_matrix,
            include_index=True,
        ),
        _csv("pair_statistics_csv", "Pair statistics", "_pair_statistics", result.pair_statistics),
        _csv(
            "per_cell_neighborhood_csv",
            "Per-cell neighborhood counts",
            "_per_cell_neighborhoods",
            result.per_cell_neighborhoods,
        ),
        *_figure_artifacts(figures, default_png=True),
        _json("parameters_json", result.parameters | display_metadata | {"warnings": result.warnings}, default=True),
    ]


def interaction_network_export_artifacts(
    result: InteractionNetworkResult,
    figures: dict[str, Figure],
) -> list[ExportArtifact]:
    """Describe Region Interaction Network workbook, tables, and figures."""
    parameters = deepcopy(result.parameters)

    def workbook(path: Path) -> None:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            result.summary.to_excel(writer, sheet_name="Summary", index=False)
            result.region_assignments.to_excel(writer, sheet_name="Region assignments", index=False)
            result.cell_display_regions.to_excel(writer, sheet_name="Cell display regions", index=False)
            result.region_summary.to_excel(writer, sheet_name="Region summary", index=False)
            result.davies_bouldin.to_excel(writer, sheet_name="Davies-Bouldin", index=False)
            result.raw_adjacency.to_excel(writer, sheet_name="Raw adjacency")
            result.interaction_percentage.to_excel(writer, sheet_name="Interaction matrix")
            result.network_edges.to_excel(writer, sheet_name="Network edges", index=False)
            parameters_frame(parameters).to_excel(writer, sheet_name="Parameters", index=False)

    artifacts = [
        _artifact("workbook", "Excel workbook", ExportCategory.DATA, ".xlsx", "_results", workbook, True),
        _csv("region_assignments_csv", "Region assignments", "_region_assignments", result.region_assignments),
        _csv("cell_display_regions_csv", "Cell display Regions", "_cell_display_regions", result.cell_display_regions),
        _csv("region_summary_csv", "Region summary", "_region_summary", result.region_summary),
        _csv("davies_bouldin_csv", "Davies–Bouldin scores", "_davies_bouldin", result.davies_bouldin),
        _csv("raw_adjacency_csv", "Raw adjacency matrix", "_raw_adjacency", result.raw_adjacency, include_index=True),
        _csv(
            "interaction_matrix_csv",
            "Directional interaction matrix",
            "_interaction_matrix",
            result.interaction_percentage,
            include_index=True,
        ),
        *_figure_artifacts(figures, default_png=True, debug_png_default=False),
        _json("parameters_json", parameters | {"warnings": result.warnings}, default=True),
    ]
    return artifacts


def neighborhood_interaction_export_artifacts(
    result: NeighborhoodInteractionResult, figures: dict[str, Figure], *, section: str | None = None,
) -> list[ExportArtifact]:
    """New M4 IDs; no legacy Region artifact is renamed or overwritten."""
    snapshot = deepcopy(result)
    tables = {
        "neighborhood_labels": snapshot.labels, "neighborhood_features": snapshot.features,
        "neighborhood_summary": snapshot.cluster_summary,
        "neighborhood_pairs": snapshot.neighborhood_adjacency.pairs,
        "neighborhood_nodes": snapshot.neighborhood_adjacency.nodes,
        "celltype_pairs": snapshot.celltype_adjacency.pairs, "celltype_nodes": snapshot.celltype_adjacency.nodes,
        "cell_graph_nodes": snapshot.graph.nodes, "cell_graph_edges": snapshot.graph.edges,
    }
    indexed = {"neighborhood_composition_raw": snapshot.composition,
               "neighborhood_composition_zscore": snapshot.composition_zscore,
               "neighborhood_adjacency_observed": snapshot.neighborhood_adjacency.observed,
               "neighborhood_adjacency_expected": snapshot.neighborhood_adjacency.expected,
               "neighborhood_adjacency_ratio": snapshot.neighborhood_adjacency.ratio,
               "neighborhood_adjacency_score": snapshot.neighborhood_adjacency.score,
               "neighborhood_adjacency_row_fraction": snapshot.neighborhood_adjacency.row_fraction}
    if section not in {None, "clustering", "adjacency"}:
        raise ValueError("Unknown M4R artifact section.")
    if section is not None:
        from spatial_protein_app.visualization.neighborhood_interaction_plots import CLUSTER_FIGURES, NETWORK_FIGURES
        allowed = CLUSTER_FIGURES if section == "clustering" else NETWORK_FIGURES
        figures = {key: figure for key, figure in figures.items() if key in allowed}
    if section == "clustering":
        tables = {key: value for key, value in tables.items() if key in {
            "neighborhood_labels", "neighborhood_features", "neighborhood_summary", "cell_graph_nodes", "cell_graph_edges"}}
        indexed = {key: value for key, value in indexed.items() if key.startswith("neighborhood_composition_")}
    elif section == "adjacency":
        tables = {key: value for key, value in tables.items() if key in {
            "neighborhood_pairs", "neighborhood_nodes", "celltype_pairs", "celltype_nodes"}}
        indexed = {key: value for key, value in indexed.items() if key.startswith("neighborhood_adjacency_")}
    parameters = snapshot.parameters | {"warnings": snapshot.warnings}
    if section is not None:
        parameters["m4r_ui"] = {"result_section": section, "version": "2.2.1",
            "source_module": "5.2", "knn_k_applicability": "not applicable when method=delaunay",
            "fixed_graph_controls": "M4 defaults: delaunay 2d / min=0 / max=None / No ROI / duplicate=reject",
            "legacy_marker_kmeans": "not available in formal UI; NOT equivalent to original requirement 5.2"}
    return [*[_csv(f"{name}_csv", name.replace("_", " "), f"_{name}", table) for name, table in tables.items()],
            *[_csv(f"{name}_csv", name.replace("_", " "), f"_{name}", table, include_index=True)
              for name, table in indexed.items()],
            *_figure_artifacts({key: _snapshot_figure(fig) for key, fig in figures.items()}, default_png=True),
            _json("parameters_json", parameters, default=True)]


def _snapshot_figure(figure: Figure) -> Figure:
    """Freeze live GUI figures before worker export; never resize/clear their canvas."""

    return cast(Figure, pickle.loads(pickle.dumps(figure, protocol=pickle.HIGHEST_PROTOCOL)))


def _figure_artifacts(
    figures: dict[str, Figure],
    *,
    default_png: bool,
    debug_png_default: bool = True,
) -> list[ExportArtifact]:
    artifacts: list[ExportArtifact] = []
    for name, figure in figures.items():
        title = name.replace("_", " ").title()
        default = default_png and (debug_png_default or "debug" not in name)
        artifacts.extend(_figure_pair(name, title, f"_{name}", figure, png_default=default))
    return artifacts


def _figure_pair(
    artifact_id: str,
    display_name: str,
    suffix: str,
    figure: Figure,
    *,
    png_default: bool,
) -> list[ExportArtifact]:
    return [
        _artifact(
            f"{artifact_id}_png",
            f"{display_name} (.png)",
            ExportCategory.FIGURES,
            ".png",
            suffix,
            lambda path: figure.savefig(path, dpi=300),
            png_default,
        ),
        _artifact(
            f"{artifact_id}_svg",
            f"{display_name} (.svg)",
            ExportCategory.VECTOR_FIGURES,
            ".svg",
            suffix,
            lambda path: figure.savefig(path),
        ),
    ]


def _csv(
    artifact_id: str,
    display_name: str,
    suffix: str,
    table: pd.DataFrame,
    *,
    include_index: bool = False,
    default: bool = False,
) -> ExportArtifact:
    return _artifact(
        artifact_id,
        f"{display_name} (.csv)",
        ExportCategory.DATA,
        ".csv",
        suffix,
        lambda path: table.to_csv(path, index=include_index, float_format="%.17g"),
        default,
    )


def _json(artifact_id: str, payload: dict[str, Any], *, default: bool) -> ExportArtifact:
    payload = deepcopy(payload)
    def produce(path: Path) -> None:
        write_parameters_json(payload, path)

    return _artifact(
        artifact_id,
        "Parameters (.json)",
        ExportCategory.METADATA,
        ".json",
        "_parameters",
        produce,
        default,
    )


def _artifact(
    artifact_id: str,
    display_name: str,
    category: ExportCategory,
    extension: str,
    suffix: str,
    producer: Callable[[Path], None],
    default: bool = False,
) -> ExportArtifact:
    return ExportArtifact(artifact_id, display_name, category, extension, suffix, producer, default)
