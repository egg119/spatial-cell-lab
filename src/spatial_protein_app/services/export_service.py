"""Legacy batch-export compatibility APIs and shared serialization utilities.

The export_*_result entry points are deprecated for product use. Formal GUI
exports use export_artifact_providers + selective_export + ExportResultsDialog.
Keep parameters_frame, safe_filename_component, timestamped_stem and JSON
serialization helpers: production still uses them. Do not remove this module.
Developer validation exports also remain available outside normal navigation.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd
from matplotlib.figure import Figure

from spatial_protein_app.analysis.clustering import KMeansResult
from spatial_protein_app.analysis.heatmap import GridAggregationResult
from spatial_protein_app.models.colocalization_results import (
    ColocalizationResult,
    NeighborhoodCorrelationMatrixResult,
)
from spatial_protein_app.models.density_results import CellDensityResult
from spatial_protein_app.models.interaction_network_results import InteractionNetworkResult
from spatial_protein_app.models.neighborhood_results import NeighborhoodResult
from spatial_protein_app.models.point_pattern_results import PointPatternResult
from spatial_protein_app.models.spatial_results import LocalDensityResult, NearestNeighborResult, ValidationComparisonResult


def safe_filename_component(value: str) -> str:
    """Return a Windows-safe, compact filename component without identifiable path separators."""

    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", value).strip(" ._")
    return cleaned[:80] or "analysis"


def timestamped_stem(sample: str, analysis_name: str, timestamp: datetime | None = None) -> str:
    """Build a deterministic-safe export stem containing sample, analysis, and UTC timestamp."""

    moment = timestamp or datetime.now(UTC)
    return "_".join([safe_filename_component(sample), safe_filename_component(analysis_name), moment.strftime("%Y%m%dT%H%M%SZ")])


def write_parameters_json(parameters: dict[str, Any], path: Path) -> Path:
    """Write a pretty JSON parameter snapshot, converting dataclasses and NumPy-like scalars safely."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(parameters, default=_json_default, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def export_expression_result(
    grid: GridAggregationResult,
    figure: Figure,
    parameters: dict[str, Any],
    output_dir: Path,
    *,
    sample_label: str,
    smoothed_grid: GridAggregationResult | None = None,
) -> dict[str, Path]:
    """Deprecated batch export; use expression artifacts and selective export."""

    _warn_deprecated_export("export_expression_result", "expression_export_artifacts + export_selected_artifacts")

    stem = timestamped_stem(sample_label, "expression_heatmap")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}_grid.csv"
    png_path = output_dir / f"{stem}.png"
    svg_path = output_dir / f"{stem}.svg"
    json_path = output_dir / f"{stem}_parameters.json"
    grid.table.to_csv(csv_path, index=False)
    figure.savefig(png_path, dpi=300)
    figure.savefig(svg_path)
    write_parameters_json(parameters, json_path)
    paths = {"grid_csv": csv_path, "png": png_path, "svg": svg_path, "parameters_json": json_path}
    if smoothed_grid is not None:
        smoothed_path = output_dir / f"{stem}_smoothed_grid.csv"
        smoothed_grid.table.to_csv(smoothed_path, index=False)
        paths["smoothed_grid_csv"] = smoothed_path
    return paths


def export_kmeans_result(
    result: KMeansResult,
    output_dir: Path,
    *,
    sample_label: str,
    cluster_figure: Figure | None = None,
    heatmap_figure: Figure | None = None,
) -> dict[str, Path]:
    """Deprecated batch export; use K-means artifacts and selective export."""

    _warn_deprecated_export("export_kmeans_result", "kmeans_export_artifacts + export_selected_artifacts")

    stem = timestamped_stem(sample_label, "kmeans")
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"{stem}_data_with_results.xlsx"
    summary_path = output_dir / f"{stem}_cluster_summary.xlsx"
    json_path = output_dir / f"{stem}_parameters.json"
    with pd.ExcelWriter(data_path, engine="openpyxl") as writer:
        result.labeled_frame.to_excel(writer, sheet_name="data_with_results", index=False)
    with pd.ExcelWriter(summary_path, engine="openpyxl") as writer:
        result.summary.summary.to_excel(writer, sheet_name="summary", index=False)
        result.summary.centers.to_excel(writer, sheet_name="centers", index=False)
        pd.DataFrame(sorted(result.parameters.items()), columns=["parameter", "value"]).to_excel(
            writer, sheet_name="parameters", index=False
        )
        result.summary.feature_matrix.to_excel(writer, sheet_name="cluster_feature_mean")
    write_parameters_json(result.parameters, json_path)
    paths: dict[str, Path] = {
        "data_with_results": data_path,
        "cluster_summary": summary_path,
        "parameters_json": json_path,
    }
    if cluster_figure is not None:
        paths.update(_save_figure(cluster_figure, output_dir / f"{stem}_spatial_clusters"))
    if heatmap_figure is not None:
        paths.update(_save_figure(heatmap_figure, output_dir / f"{stem}_cluster_features", prefix="feature_heatmap_"))
    return paths


def export_spatial_validation_result(
    result: NearestNeighborResult | LocalDensityResult,
    output_dir: Path,
) -> dict[str, Path]:
    """Export one Phase 2A result without reducing float64 comparison precision."""

    analysis = str(result.parameters["analysis"])
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{analysis}.csv"
    parameters_path = output_dir / f"{analysis}_parameters.json"
    result.table.to_csv(csv_path, index=False, float_format="%.17g")
    write_parameters_json(result.parameters | {"warnings": result.warnings}, parameters_path)
    return {"validation_csv": csv_path, "parameters_json": parameters_path}


def export_nearest_neighbor_result(
    result: NearestNeighborResult,
    output_dir: Path,
    *,
    sample_label: str,
    figures: dict[str, Figure] | None = None,
) -> dict[str, Path]:
    """Deprecated batch export; use nearest artifacts and selective export."""

    _warn_deprecated_export("export_nearest_neighbor_result", "nearest_export_artifacts + export_selected_artifacts")

    stem = timestamped_stem(sample_label, "nearest_neighbor")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}.csv"
    workbook = output_dir / f"{stem}.xlsx"
    parameters_path = output_dir / f"{stem}_parameters.json"
    result.table.to_csv(csv_path, index=False, float_format="%.17g")
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        result.table.to_excel(writer, sheet_name="nearest_distances", index=False)
        result.summary.to_excel(writer, sheet_name="statistics", index=False)
        _parameters_frame(result.parameters).to_excel(writer, sheet_name="parameters", index=False)
    write_parameters_json(result.parameters | {"warnings": result.warnings}, parameters_path)
    paths: dict[str, Path] = {
        "nearest_csv": csv_path,
        "workbook": workbook,
        "parameters_json": parameters_path,
    }
    for name, figure in (figures or {}).items():
        paths.update(_save_figure(figure, output_dir / f"{stem}_{safe_filename_component(name)}", prefix=f"{name}_"))
    return paths


def export_phase2a_validation_package(
    output_dir: Path,
    *,
    nearest_neighbor: NearestNeighborResult | None = None,
    local_density: LocalDensityResult | None = None,
) -> dict[str, Path]:
    """Create a timestamped validation directory containing completed Phase 2A analyses."""

    if nearest_neighbor is None and local_density is None:
        raise ValueError("Run nearest-neighbor or local-density analysis before exporting a validation package.")
    package_base = output_dir / f"validation_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    package = package_base
    suffix = 2
    while package.exists():
        package = package_base.with_name(f"{package_base.name}_{suffix}")
        suffix += 1
    package.mkdir(parents=True, exist_ok=False)
    paths: dict[str, Path] = {}
    parameters: dict[str, Any] = {"package": "CytoMAP validation", "analyses": {}}
    if nearest_neighbor is not None:
        path = package / "nearest_neighbor.csv"
        nearest_neighbor.table.to_csv(path, index=False, float_format="%.17g")
        paths["nearest_neighbor_csv"] = path
        parameters["analyses"]["nearest_neighbor"] = nearest_neighbor.parameters | {"warnings": nearest_neighbor.warnings}
    if local_density is not None:
        path = package / "local_density.csv"
        local_density.table.to_csv(path, index=False, float_format="%.17g")
        paths["local_density_csv"] = path
        parameters["analyses"]["local_density"] = local_density.parameters | {"warnings": local_density.warnings}
    parameters_path = package / "parameters.json"
    write_parameters_json(parameters, parameters_path)
    paths["parameters_json"] = parameters_path
    return paths


def export_validation_comparison(result: ValidationComparisonResult, output_dir: Path) -> dict[str, Path]:
    """Export row-level differences and machine-readable comparison summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = output_dir / "comparison.csv"
    summary_path = output_dir / "comparison_summary.json"
    result.table.to_csv(comparison_path, index=False, float_format="%.17g")
    write_parameters_json({"summary": result.summary, "parameters": result.parameters}, summary_path)
    return {"comparison_csv": comparison_path, "comparison_summary_json": summary_path}


def export_cell_density_result(
    result: CellDensityResult,
    output_dir: Path,
    *,
    sample_label: str,
    figure: Figure | None = None,
) -> dict[str, Path]:
    """Deprecated batch export; use cell-density artifacts and selective export."""

    _warn_deprecated_export("export_cell_density_result", "cell_density_export_artifacts + export_selected_artifacts")

    stem = timestamped_stem(sample_label, "cell_density")
    output_dir.mkdir(parents=True, exist_ok=True)
    cell_csv = output_dir / f"{stem}_cells.csv"
    workbook = output_dir / f"{stem}.xlsx"
    parameters_path = output_dir / f"{stem}_parameters.json"
    result.table.to_csv(cell_csv, index=False, float_format="%.17g")
    grid_tables = [grid.table for grid in result.grids.values()]
    combined_grid = pd.concat(grid_tables, ignore_index=True) if grid_tables else pd.DataFrame()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        result.table.to_excel(writer, sheet_name="cell_density", index=False)
        result.statistics.to_excel(writer, sheet_name="statistics", index=False)
        combined_grid.to_excel(writer, sheet_name="raw_density_grid", index=False)
        _parameters_frame(result.parameters).to_excel(writer, sheet_name="parameters", index=False)
    paths: dict[str, Path] = {"cells_csv": cell_csv, "workbook": workbook}
    for sample, grid in result.grids.items():
        grid_path = output_dir / f"{stem}_{safe_filename_component(sample)}_raw_grid.csv"
        grid.table.to_csv(grid_path, index=False, float_format="%.17g")
        paths[f"raw_grid_csv_{safe_filename_component(sample)}"] = grid_path
    write_parameters_json(result.parameters | {"warnings": result.warnings}, parameters_path)
    paths["parameters_json"] = parameters_path
    if figure is not None:
        paths.update(_save_figure(figure, output_dir / f"{stem}_density_map", prefix="density_map_"))
    return paths


def export_neighborhood_result(
    result: NeighborhoodResult,
    output_dir: Path,
    *,
    sample_label: str,
    figures: dict[str, Figure] | None = None,
) -> dict[str, Path]:
    """Deprecated batch export; use neighborhood artifacts and selective export."""

    _warn_deprecated_export("export_neighborhood_result", "neighborhood_export_artifacts + export_selected_artifacts")

    stem = timestamped_stem(sample_label, "neighborhood")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}.csv"
    workbook = output_dir / f"{stem}.xlsx"
    parameters_path = output_dir / f"{stem}_parameters.json"
    result.table.to_csv(csv_path, index=False, float_format="%.17g")
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        result.table.to_excel(writer, sheet_name="neighborhoods", index=False)
        _parameters_frame(result.parameters).to_excel(writer, sheet_name="parameters", index=False)
    write_parameters_json(
        result.parameters | {"population_columns": result.population_columns, "warnings": result.warnings},
        parameters_path,
    )
    paths: dict[str, Path] = {"neighborhood_csv": csv_path, "workbook": workbook, "parameters_json": parameters_path}
    for name, figure in (figures or {}).items():
        paths.update(_save_figure(figure, output_dir / f"{stem}_{safe_filename_component(name)}", prefix=f"{name}_"))
    return paths


def export_colocalization_result(
    result: ColocalizationResult,
    output_dir: Path,
    *,
    sample_label: str,
    correlation_matrix: NeighborhoodCorrelationMatrixResult | None = None,
    figures: dict[str, Figure] | None = None,
) -> dict[str, Path]:
    """Deprecated batch export; use colocalization artifacts and selective export."""

    _warn_deprecated_export("export_colocalization_result", "colocalization_export_artifacts + export_selected_artifacts")

    stem = timestamped_stem(sample_label, "colocalization")
    output_dir.mkdir(parents=True, exist_ok=True)
    workbook = output_dir / f"{stem}.xlsx"
    parameters_path = output_dir / f"{stem}_parameters.json"
    nearest = pd.concat(
        (
            result.nearest_a_to_b.assign(direction="A_to_B"),
            result.nearest_b_to_a.assign(direction="B_to_A"),
        ),
        ignore_index=True,
    )
    neighbors = pd.concat((result.neighbors_a_to_b, result.neighbors_b_to_a), ignore_index=True)
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        result.overview.to_excel(writer, sheet_name="summary", index=False)
        nearest.to_excel(writer, sheet_name="nearest_distances", index=False)
        neighbors.to_excel(writer, sheet_name="neighbor_counts", index=False)
        result.grid_neighborhoods.to_excel(writer, sheet_name="grid_neighborhoods", index=False)
        if correlation_matrix is not None:
            correlation_matrix.correlations.to_excel(writer, sheet_name="correlation_matrix")
            correlation_matrix.p_values.to_excel(writer, sheet_name="correlation_p_values")
        _parameters_frame(result.parameters).to_excel(writer, sheet_name="parameters", index=False)
    paths: dict[str, Path] = {"workbook": workbook}
    csv_tables = {
        "summary": result.overview,
        "nearest_distances": nearest,
        "neighbor_counts": neighbors,
        "grid_neighborhoods": result.grid_neighborhoods,
    }
    if correlation_matrix is not None:
        csv_tables["correlation_matrix"] = correlation_matrix.correlations
    for name, table in csv_tables.items():
        path = output_dir / f"{stem}_{name}.csv"
        table.to_csv(path, index=name == "correlation_matrix", float_format="%.17g")
        paths[f"{name}_csv"] = path
    parameter_payload: dict[str, Any] = result.parameters | {
        "warnings": result.warnings,
        "pearson": asdict(result.correlation),
    }
    if correlation_matrix is not None:
        parameter_payload["correlation_matrix_parameters"] = correlation_matrix.parameters
    write_parameters_json(parameter_payload, parameters_path)
    paths["parameters_json"] = parameters_path
    for name, figure in (figures or {}).items():
        paths.update(_save_figure(figure, output_dir / f"{stem}_{safe_filename_component(name)}", prefix=f"{name}_"))
    return paths


def export_point_pattern_result(
    result: PointPatternResult,
    output_dir: Path,
    *,
    sample_label: str,
    figures: dict[str, Figure],
    full: bool = False,
) -> dict[str, Path]:
    """Deprecated batch export; use point-pattern artifacts and selective export.

    Quick export contains the workbook, three PNG figures, and parameters JSON.
    Full export additionally contains the unrounded statistics CSV and SVG figures.
    """

    _warn_deprecated_export("export_point_pattern_result", "point_pattern_export_artifacts + export_selected_artifacts")
    required_figures = {"spatial_map", "ripley_l", "ripley_l_minus_r"}
    missing_figures = required_figures - set(figures)
    if missing_figures:
        raise ValueError(f"Point-pattern export is missing figures: {', '.join(sorted(missing_figures))}.")
    stem = timestamped_stem(sample_label, "point_pattern")
    output_dir.mkdir(parents=True, exist_ok=True)
    workbook = output_dir / f"{stem}.xlsx"
    parameters_path = output_dir / f"{stem}_parameters.json"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        result.summary.to_excel(writer, sheet_name="Summary", index=False)
        result.statistics.to_excel(writer, sheet_name="Ripley statistics", index=False)
        _parameters_frame(result.parameters).to_excel(writer, sheet_name="Parameters", index=False)
    write_parameters_json(result.parameters | {"warnings": result.warnings}, parameters_path)
    paths: dict[str, Path] = {"workbook": workbook, "parameters_json": parameters_path}
    for name in sorted(required_figures):
        png_path = output_dir / f"{stem}_{name}.png"
        figures[name].savefig(png_path, dpi=300)
        paths[f"{name}_png"] = png_path
        if full:
            svg_path = output_dir / f"{stem}_{name}.svg"
            figures[name].savefig(svg_path)
            paths[f"{name}_svg"] = svg_path
    if full:
        statistics_path = output_dir / f"{stem}_statistics.csv"
        result.statistics.to_csv(statistics_path, index=False, float_format="%.17g")
        paths["statistics_csv"] = statistics_path
    return paths


def export_interaction_network_result(
    result: InteractionNetworkResult,
    output_dir: Path,
    *,
    sample_label: str,
    figures: dict[str, Figure],
    full: bool = False,
) -> dict[str, Path]:
    """Deprecated batch export; use interaction-network artifacts and selective export."""

    _warn_deprecated_export(
        "export_interaction_network_result",
        "interaction_network_export_artifacts + export_selected_artifacts",
    )

    required_figures = {"region_point_map", "davies_bouldin", "interaction_matrix", "region_network"}
    missing_figures = required_figures - set(figures)
    if missing_figures:
        raise ValueError(f"Interaction Network export is missing figures: {', '.join(sorted(missing_figures))}.")
    stem = timestamped_stem(sample_label, "region_interaction_network")
    output_dir.mkdir(parents=True, exist_ok=True)
    workbook = output_dir / f"{stem}.xlsx"
    parameters_path = output_dir / f"{stem}_parameters.json"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        result.summary.to_excel(writer, sheet_name="Summary", index=False)
        result.region_assignments.to_excel(writer, sheet_name="Region assignments", index=False)
        result.cell_display_regions.to_excel(writer, sheet_name="Cell display regions", index=False)
        result.region_summary.to_excel(writer, sheet_name="Region summary", index=False)
        result.davies_bouldin.to_excel(writer, sheet_name="Davies-Bouldin", index=False)
        result.raw_adjacency.to_excel(writer, sheet_name="Raw adjacency")
        result.interaction_percentage.to_excel(writer, sheet_name="Interaction matrix")
        result.network_edges.to_excel(writer, sheet_name="Network edges", index=False)
        _parameters_frame(result.parameters).to_excel(writer, sheet_name="Parameters", index=False)
    write_parameters_json(result.parameters | {"warnings": result.warnings}, parameters_path)
    paths: dict[str, Path] = {"workbook": workbook, "parameters_json": parameters_path}
    for name in sorted(required_figures):
        png_path = output_dir / f"{stem}_{name}.png"
        figures[name].savefig(png_path, dpi=300)
        paths[f"{name}_png"] = png_path
        if full:
            svg_path = output_dir / f"{stem}_{name}.svg"
            figures[name].savefig(svg_path)
            paths[f"{name}_svg"] = svg_path
    if full:
        debug_figure = figures.get("region_raster_map_debug")
        if debug_figure is not None:
            png_path = output_dir / f"{stem}_region_raster_map_debug.png"
            svg_path = output_dir / f"{stem}_region_raster_map_debug.svg"
            debug_figure.savefig(png_path, dpi=300)
            debug_figure.savefig(svg_path)
            paths["region_raster_map_debug_png"] = png_path
            paths["region_raster_map_debug_svg"] = svg_path
        tables = {
            "region_assignments": (result.region_assignments, False),
            "cell_display_regions": (result.cell_display_regions, False),
            "region_summary": (result.region_summary, False),
            "davies_bouldin": (result.davies_bouldin, False),
            "raw_adjacency_matrix": (result.raw_adjacency, True),
            "interaction_matrix": (result.interaction_percentage, True),
        }
        for name, (table, include_index) in tables.items():
            path = output_dir / f"{stem}_{name}.csv"
            table.to_csv(path, index=include_index, float_format="%.17g")
            paths[f"{name}_csv"] = path
    return paths


def _save_figure(figure: Figure, stem: Path, prefix: str = "cluster_") -> dict[str, Path]:
    """Save both publication-friendly raster and vector versions of a supplied figure."""

    png_path = stem.with_suffix(".png")
    svg_path = stem.with_suffix(".svg")
    figure.savefig(png_path, dpi=300)
    figure.savefig(svg_path)
    return {f"{prefix}png": png_path, f"{prefix}svg": svg_path}


def _warn_deprecated_export(name: str, replacement: str) -> None:
    """Identify compatibility-only batch APIs without affecting product exports."""

    warnings.warn(
        f"{name} is deprecated; use {replacement} instead.",
        DeprecationWarning,
        stacklevel=2,
    )


def parameters_frame(parameters: dict[str, Any]) -> pd.DataFrame:
    """Represent nested parameter values safely in an Excel worksheet."""

    rows: list[dict[str, Any]] = []
    for key, value in sorted(parameters.items()):
        if isinstance(value, (dict, list, tuple, set)) or is_dataclass(value):
            rendered = json.dumps(value, default=_json_default, ensure_ascii=False, sort_keys=True)
        else:
            rendered = value.item() if hasattr(value, "item") else value
        rows.append({"parameter": key, "value": rendered})
    return pd.DataFrame(rows)


_parameters_frame = parameters_frame


def _json_default(value: Any) -> Any:
    """Serialize small scientific/parameter objects without changing analysis values."""

    if is_dataclass(value):
        return asdict(cast(Any, value))
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Cannot serialize value of type {type(value).__name__}")
