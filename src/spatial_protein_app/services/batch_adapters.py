"""Thin snapshots of formal panel settings for the serial batch scheduler."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from threading import Event
from typing import Any, Literal, cast

from PySide6.QtCore import Qt

from spatial_protein_app.analysis.cell_connections import run_cell_connections
from spatial_protein_app.analysis.colocalization import (
    ColocalizationConfig,
    compute_population_correlation_matrix,
    run_colocalization,
)
from spatial_protein_app.analysis.cpcf import run_cpcf
from spatial_protein_app.analysis.grid_cooccurrence import run_grid_cooccurrence
from spatial_protein_app.analysis.heatmap import (
    aggregate_expression_grid,
    build_expression_plot,
    create_point_expression_data,
    smooth_expression_grid,
)
from spatial_protein_app.analysis.kernel_density import run_kernel_density
from spatial_protein_app.analysis.local_association import run_local_association
from spatial_protein_app.analysis.nearest_neighbor import run_nearest_neighbor
from spatial_protein_app.analysis.neighborhood import NeighborhoodConfig, run_neighborhood
from spatial_protein_app.analysis.neighborhood_interaction import run_neighborhood_interaction
from spatial_protein_app.analysis.point_pattern import run_point_pattern
from spatial_protein_app.analysis.protein_neighborhood_coenrichment import (
    ProteinNeighborhoodCoenrichmentConfig,
    run_protein_neighborhood_coenrichment,
)
from spatial_protein_app.analysis.protein_spatial_scores import compute_multi_protein_spatial_scores
from spatial_protein_app.analysis.spatial_colocalization import SpatialColocalizationIndexConfig, run_spatial_colocalization_index
from spatial_protein_app.analysis.tumor_immune_boundary import (
    TumorImmuneBoundaryConfig,
    run_tumor_immune_boundary,
    validate_distance_band_edges,
)
from spatial_protein_app.models.cpcf_results import CPCFConfig
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.export_artifact import ExportArtifact
from spatial_protein_app.models.local_association_results import LocalAssociationConfig
from spatial_protein_app.models.neighborhood_interaction_results import NeighborhoodInteractionResult
from spatial_protein_app.services.batch_analysis import AnalysisTaskSpec
from spatial_protein_app.services.batch_methods import METHOD_BY_ID
from spatial_protein_app.services.export_artifact_providers import (
    cell_connection_export_artifacts,
    colocalization_export_artifacts,
    cpcf_export_artifacts,
    expression_export_artifacts,
    grid_cooccurrence_export_artifacts,
    kernel_density_export_artifacts,
    local_association_export_artifacts,
    nearest_export_artifacts,
    neighborhood_interaction_export_artifacts,
    point_pattern_export_artifacts,
    protein_coenrichment_export_artifacts,
    spatial_colocalization_export_artifacts,
    tumor_boundary_export_artifacts,
)
from spatial_protein_app.services.selection_exports import namespace_artifacts
from spatial_protein_app.ui.spatial_colocalization_panel import SpatialColocalizationIndexPanel
from spatial_protein_app.ui.tumor_boundary_panel import TumorImmuneBoundaryPanel
from spatial_protein_app.ui.widgets.spatial_controls import coordinate_unit_label, selected_population, selected_populations
from spatial_protein_app.visualization.cell_connection_plots import build_cell_connection_figures
from spatial_protein_app.visualization.cpcf_plots import build_cpcf_figures
from spatial_protein_app.visualization.grid_cooccurrence_plots import build_grid_cooccurrence_figures
from spatial_protein_app.visualization.kernel_density_plots import build_kernel_density_figures
from spatial_protein_app.visualization.local_association_plots import build_local_association_figures
from spatial_protein_app.visualization.neighborhood_interaction_plots import (
    CLUSTER_FIGURES,
    NETWORK_FIGURES,
    build_neighborhood_interaction_figures,
)
from spatial_protein_app.visualization.phase2b_plots import (
    build_correlation_heatmap,
    build_correlation_scatter,
    build_directional_histograms,
    build_two_population_map,
)
from spatial_protein_app.visualization.point_pattern_plots import build_point_pattern_figures
from spatial_protein_app.visualization.protein_coenrichment_plots import (
    build_multi_protein_spatial_map,
    build_protein_coenrichment_heatmap,
)
from spatial_protein_app.visualization.spatial_proximity_plots import build_nearest_neighbor_figures

Progress = Callable[[int, str], None]
Work = Callable[[Event, Progress], tuple[object, list[ExportArtifact]]]


def _checked_values(widget: Any) -> tuple[Any, ...]:
    return tuple(
        widget.item(index).data(Qt.ItemDataRole.UserRole)
        for index in range(widget.count())
        if widget.item(index).checkState() == Qt.CheckState.Checked
    )


def capture_module_spec(
    module_id: str,
    dataset: SpatialDataset,
    main_window: Any,
    sample_id: str,
    *,
    cell_mode: bool = True,
    protein_mode: bool = False,
    method_id: str | None = None,
) -> AnalysisTaskSpec:
    """Read widgets once on the GUI thread; workers only receive frozen values."""

    panels = main_window.spatial_analysis_panel
    error: str | None = None
    config: Any = None
    work: Work
    def unavailable(_cancel: Event, _progress: Progress) -> tuple[object, list[ExportArtifact]]:
        return None, []
    work = unavailable
    try:
        if module_id == "protein_expression":
            panel = main_window.heatmap_panel
            columns = panel.selected_expression_columns()
            if not columns:
                raise ValueError("缺少可用的蛋白表达列。")
            config = {
                "expression_column": columns[0], "expression_columns": columns, "sample_id": sample_id,
                "mode": panel.mode_box.currentText(), "aggregation": panel.aggregate_box.currentText(),
                "bin_size": panel.bin_spin.value(), "log1p": panel.log_box.isChecked(),
                "sigma": panel.smooth_spin.value(), "clip": panel.percentile_box.isChecked(),
                "invert_y": panel.invert_y_box.isChecked(), "equal_aspect": panel.aspect_box.isChecked(),
            }

            def run_expression(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                options = config
                if len(columns) > 1:
                    results, artifacts = {}, []
                    for index, column in enumerate(columns):
                        if cancel.is_set():
                            return None, []
                        result, outputs = expression_one(options | {"expression_column": column}, cancel, progress)
                        results[column] = result
                        artifacts.extend(namespace_artifacts(outputs, f"protein_{index + 1:02d}", column))
                    return results, artifacts
                return expression_one(options, cancel, progress)

            def expression_one(options: dict[str, Any], cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                points = create_point_expression_data(
                    dataset, x_column=dataset.x_column, y_column=dataset.y_column,
                    expression_column=options["expression_column"], sample_ids=[sample_id], log1p=options["log1p"],
                )
                if cancel.is_set():
                    return points, []
                grid = smoothed = None
                display: Any = points
                if options["mode"] == "grid":
                    grid = aggregate_expression_grid(points, aggregation=options["aggregation"], bin_size=options["bin_size"])
                    smoothed = smooth_expression_grid(grid, options["sigma"]) if options["sigma"] > 0 else None
                    display = smoothed or grid
                plot = build_expression_plot(
                    display, mode=options["mode"], percentile_clip=(1.0, 99.0) if options["clip"] else None,
                    invert_y=options["invert_y"], equal_aspect=options["equal_aspect"], coordinate_unit=dataset.coordinate_unit,
                )
                plot.parameters.update({**points.parameters, **plot.parameters})
                return plot, expression_export_artifacts(
                    grid, plot.figure, plot.parameters | {"coordinate_unit": dataset.coordinate_unit},
                    smoothed_grid=smoothed,
                )
            work = run_expression

        elif module_id == "kmeans":
            panel = main_window.kmeans_panel
            config = panel.analysis_config(sample_id=sample_id)

            def run_clustering(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                result = run_neighborhood_interaction(dataset, config, cancel_event=cancel, progress=progress)
                figures = build_neighborhood_interaction_figures(result, keys=CLUSTER_FIGURES, cancel_event=cancel)
                return result, neighborhood_interaction_export_artifacts(result, figures, section="clustering")
            work = run_clustering

        elif module_id == "colocalization":
            panel = panels.colocalization_panel
            if method_id == "grid" or (method_id is None and panel.analysis_mode.currentData() == "grid"):
                grid_config = panel.grid_panel.analysis_config(sample_id=sample_id)

                def run_grid(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                    result = run_grid_cooccurrence(dataset, grid_config, cancel_event=cancel, progress=progress)
                    figures = build_grid_cooccurrence_figures(result)
                    return result, grid_cooccurrence_export_artifacts(result, figures)

                return AnalysisTaskSpec(module_id, grid_config, run_grid)
            if method_id == "connections" or (method_id is None and panel.analysis_mode.currentData() == "graph"):
                connection_config = panel.connection_config(sample_id=sample_id)

                def run_connections(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                    result = run_cell_connections(dataset, connection_config, cancel_event=cancel, progress=progress)
                    figures = build_cell_connection_figures(result)
                    return result, cell_connection_export_artifacts(result, figures)

                return AnalysisTaskSpec(module_id, connection_config, run_connections)
            column = str(panel.phenotype_source.currentData()) if panel.phenotype_source.currentData() else None
            config = ColocalizationConfig(
                selected_population(column, panel.population_a), selected_population(column, panel.population_b),
                radius=panel.radius.value(), sample_ids=[sample_id], dimensions=cast(Literal["2d", "3d"], panel.dimensions.currentData()),
                grid_spacing=panel.grid_spacing.value(),
            )
            matrix_populations = list(selected_populations(panel.matrix_populations, column))
            for population in (config.population_a, config.population_b):
                if population not in matrix_populations:
                    matrix_populations.append(population)
            if not column or config.population_a == config.population_b:
                raise ValueError("请选择两个不同的细胞群体。")
            nearest_log = panel.log_distance_axis.isChecked()
            count_log = panel.log_neighbor_count_axis.isChecked()

            def run_coloc(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                result = run_colocalization(dataset, config, cancel_event=cancel, progress=progress)
                if {p.label for p in matrix_populations} == {config.population_a.label, config.population_b.label}:
                    table = result.grid_neighborhoods
                    columns = {
                        config.population_a.label: str(result.parameters["population_a_grid_count_column"]),
                        config.population_b.label: str(result.parameters["population_b_grid_count_column"]),
                    }
                else:
                    neighborhoods = run_neighborhood(dataset, NeighborhoodConfig(
                        center_mode="grid", populations=tuple(matrix_populations), radius=config.radius,
                        sample_ids=[sample_id], dimensions=config.dimensions, grid_spacing=config.grid_spacing,
                    ), cancel_event=cancel)
                    table = neighborhoods.table
                    columns = {label: mapping["count"] for label, mapping in neighborhoods.population_columns.items()}
                matrix = compute_population_correlation_matrix(table, columns)
                label_a, label_b = config.population_a.label, config.population_b.label
                result.parameters.update({
                    "distance_display_xscale": "log" if nearest_log else "linear",
                    "log_display_nonpositive_policy": "omit from plot and annotate count; raw values retained",
                    "neighbor_count_display_xscale": "symlog_zero_preserving" if count_log else "linear",
                    "neighbor_count_zero_policy": "retain zero-neighbor cells in the displayed histogram",
                    "neighbor_count_histogram_bins": "integer-centered contiguous bins",
                })
                figures = {
                    "nearest_distance": build_directional_histograms(result.nearest_a_to_b, result.nearest_b_to_a,
                        label_a=label_a, label_b=label_b, value_column="nearest_distance",
                        x_label=f"Nearest distance ({coordinate_unit_label(dataset.coordinate_unit)})", log_x=nearest_log),
                    "neighbor_counts": build_directional_histograms(result.neighbors_a_to_b, result.neighbors_b_to_a,
                        label_a=label_a, label_b=label_b, value_column="neighbor_count", x_label="Neighbor count",
                        log_x=count_log, preserve_zero_on_log=True, discrete_integer=True),
                    "spatial_map": build_two_population_map(result.nearest_a_to_b, result.nearest_b_to_a,
                        label_a=label_a, label_b=label_b, coordinate_unit=dataset.coordinate_unit),
                    "correlation_matrix": build_correlation_heatmap(matrix.correlations),
                    "correlation_scatter": build_correlation_scatter(
                        result.grid_neighborhoods,
                        a_count_column=str(result.parameters["population_a_grid_count_column"]),
                        b_count_column=str(result.parameters["population_b_grid_count_column"]),
                        label_a=label_a, label_b=label_b,
                        pearson_r=result.correlation.coefficient, p_value=result.correlation.p_value,
                    ),
                }
                return result, colocalization_export_artifacts(result, correlation_matrix=matrix, figures=figures)
            work = run_coloc

        elif module_id == "nearest_neighbor":
            panel = panels.nearest_panel
            nearest_configs = panel.analysis_configs(sample_id=sample_id)
            config = nearest_configs[0] if len(nearest_configs) == 1 else nearest_configs

            def run_nearest(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                results, artifacts = [], []
                for index, pair_config in enumerate(nearest_configs):
                    if cancel.is_set():
                        return None, []
                    result = run_nearest_neighbor(dataset, pair_config, cancel_event=cancel, progress=progress)
                    if cancel.is_set():
                        return None, []
                    figures = build_nearest_neighbor_figures(result)
                    outputs = nearest_export_artifacts(result, figures)
                    results.append(result)
                    artifacts.extend(namespace_artifacts(outputs, f"source_{index + 1:02d}",
                        str(result.parameters["source_population"])) if len(nearest_configs) > 1 else outputs)
                if len(results) > 1:
                    from spatial_protein_app.ui.selection_figures import nearest_selection_map_artifacts
                    artifacts.extend(nearest_selection_map_artifacts(tuple(results)))
                return results[0] if len(results) == 1 else tuple(results), artifacts
            work = run_nearest

        elif module_id == "cell_density":
            config = panels.cell_density_panel.analysis_config(sample_id=sample_id)

            def run_density(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                result = run_kernel_density(dataset, config, cancel_event=cancel, progress=progress)
                return result, kernel_density_export_artifacts(result, build_kernel_density_figures(result))
            work = run_density

        elif module_id == "point_pattern":
            panel = panels.point_pattern_panel
            config = panel.analysis_config(sample_id=sample_id, method_id=method_id)

            def run_pattern(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                if isinstance(config, CPCFConfig):
                    cpcf = run_cpcf(dataset, config, cancel_event=cancel, progress=progress)
                    return cpcf, cpcf_export_artifacts(cpcf, build_cpcf_figures(cpcf))
                if isinstance(config, LocalAssociationConfig):
                    local = run_local_association(dataset, config, cancel_event=cancel, progress=progress)
                    return local, local_association_export_artifacts(local, build_local_association_figures(local))
                result = run_point_pattern(dataset, config, cancel_event=cancel, progress=progress)
                figures = build_point_pattern_figures(result)
                return result, point_pattern_export_artifacts(result, figures)
            work = run_pattern

        elif module_id == "interaction_network":
            prerequisite = capture_module_spec("kmeans", dataset, main_window, sample_id)

            def run_network(_cancel: Event, _progress: Progress) -> tuple[object, list[ExportArtifact]]:
                raise ValueError("6.4 must consume the same Batch session's completed 5.2 result.")

            def consume_network(source: object, cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                result = cast(NeighborhoodInteractionResult, source)
                figures = build_neighborhood_interaction_figures(result, keys=NETWORK_FIGURES, cancel_event=cancel, progress=progress)
                return result, neighborhood_interaction_export_artifacts(result, figures, section="adjacency")

            return AnalysisTaskSpec(module_id, prerequisite.config, run_network, prerequisite.preflight_error,
                                    prerequisite=prerequisite, consume=consume_network)

        elif module_id == "tumor_immune_boundary":
            panel = panels.tumor_boundary_panel
            if dataset.get_region("tumor") is None:
                raise ValueError("缺少 Tumor region。")
            source = str(panel.phenotype_source.currentData()) if panel.phenotype_source.currentData() else ""
            populations = selected_populations(panel.populations, source)
            if not populations:
                raise ValueError("未选择免疫细胞群体。")
            edges = validate_distance_band_edges([float(value.strip()) for value in panel.band_edges.text().split(",")])
            config = TumorImmuneBoundaryConfig(source, tuple(p.value for p in populations), edges, sample_id=sample_id)
            log_x = panel.log_ecm_distance_axis.isChecked()
            histogram_population = str(panel.histogram_population.currentData() or config.selected_populations[0])
            if histogram_population not in config.selected_populations:
                histogram_population = config.selected_populations[0]

            def run_boundary(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                result = run_tumor_immune_boundary(dataset, config, cancel_event=cancel, progress=progress)
                figures = TumorImmuneBoundaryPanel._build_figures(result, dataset)
                if result.parameters.get("ecm_available", True):
                    from spatial_protein_app.visualization.tumor_boundary_plots import build_ecm_distance_histogram
                    figures["ecm_distance_histogram"] = build_ecm_distance_histogram(
                        result, histogram_population, log_x=log_x)
                    result.parameters.update({
                        "ecm_distance_display_population": histogram_population,
                        "ecm_distance_display_xscale": "log" if log_x else "linear",
                        "log_display_nonpositive_policy": "omit from plot and annotate count; raw values retained",
                    })
                return result, tumor_boundary_export_artifacts(result, figures)
            work = run_boundary

        elif module_id == "spatial_colocalization":
            panel = panels.spatial_colocalization_panel
            modes: list[tuple[str, SpatialColocalizationIndexConfig | ProteinNeighborhoodCoenrichmentConfig]] = []
            if cell_mode:
                source = str(panel.phenotype_source.currentData()) if panel.phenotype_source.currentData() else ""
                populations = selected_populations(panel.populations, source)
                role = panel.analysis_region.currentData()
                if len(populations) < 2 or role is None:
                    raise ValueError("细胞富集模式需要分析区域和至少两个细胞群体。")
                modes.append(("cell", SpatialColocalizationIndexConfig(source, tuple(p.value for p in populations),
                    radius_um=panel.radius.value(), analysis_region_role=str(role), sample_id=sample_id,
                    tumor_expansion_um=panel.expansion.value())))
            if protein_mode:
                protein = panel.protein_panel
                columns = tuple(str(c) for c in _checked_values(protein.features))
                role = protein.analysis_region.currentData()
                if len(columns) < 2 or role is None:
                    raise ValueError("蛋白共富集模式需要 ECM/Stroma 区域和至少两个 CellMean_* 蛋白。")
                modes.append(("protein", ProteinNeighborhoodCoenrichmentConfig(columns, protein.radius.value(),
                    protein.grid_spacing.value(), str(role))))
            if not modes:
                raise ValueError("所选模式缺少分析区域、群体或至少两个 CellMean_* 蛋白。")
            threshold = panel.protein_panel.spatial_threshold.value() / 100
            spatial_proteins = tuple(str(c) for c in _checked_values(panel.protein_panel.spatial_proteins))
            # An empty widget means no matrix has run yet (default: all analyzed
            # proteins). An existing, explicitly cleared checklist means no score.
            spatial_selection_exists = panel.protein_panel.spatial_proteins.count() > 0
            config = {"modes": tuple(modes), "spatial_threshold": threshold, "sample_id": sample_id,
                      "spatial_protein_columns": spatial_proteins if spatial_selection_exists else None}

            def run_spatial_coloc(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                results: dict[str, object] = {}
                artifacts: list[ExportArtifact] = []
                for mode, mode_config in config["modes"]:
                    if cancel.is_set():
                        break
                    if mode == "cell":
                        cell_config = cast(SpatialColocalizationIndexConfig, mode_config)
                        cell_result = run_spatial_colocalization_index(dataset, cell_config, cancel_event=cancel, progress=progress)
                        figures = SpatialColocalizationIndexPanel._build_figures(cell_result, dataset)
                        mode_artifacts = spatial_colocalization_export_artifacts(cell_result, figures)
                        results[mode] = cell_result
                    else:
                        protein_config = cast(ProteinNeighborhoodCoenrichmentConfig, mode_config)
                        sample_column = dataset.field_mapping.get("sample_id")
                        protein_dataset = (
                            replace(dataset, frame=dataset.frame.loc[
                                dataset.frame[sample_column].astype(str).eq(sample_id)].copy())
                            if sample_column is not None else dataset
                        )
                        protein_result = run_protein_neighborhood_coenrichment(
                            protein_dataset, protein_config, cancel_event=cancel, progress=progress)
                        requested = config["spatial_protein_columns"]
                        score_columns = (
                            protein_config.selected_protein_columns if requested is None else
                            tuple(column for column in requested if column in protein_config.selected_protein_columns)
                        )
                        spatial_figure = None
                        protein_result.parameters.update({"spatial_map_selected_proteins": list(score_columns),
                                                          "percentile_threshold": config["spatial_threshold"]})
                        if len(score_columns) >= 2:
                            try:
                                score = compute_multi_protein_spatial_scores(
                                    protein_result, score_columns, config["spatial_threshold"])
                                region = protein_dataset.get_region(protein_config.analysis_region_role)
                                spatial_figure = build_multi_protein_spatial_map(score, clip_geometry=region.geometry if region else None)
                                protein_result.spatial_score = score
                            except ValueError as error:
                                protein_result.warnings.append(f"Multi-protein spatial map omitted: {error}")
                        else:
                            protein_result.warnings.append(
                                "Multi-protein spatial map omitted: select at least two of the analyzed proteins. "
                                "Protein correlation and abundance results are retained."
                            )
                        figure = build_protein_coenrichment_heatmap(protein_result)
                        mode_artifacts = protein_coenrichment_export_artifacts(
                            protein_result, figure, spatial_figure)
                        results[mode] = protein_result
                    artifacts.extend(ExportArtifact(f"{mode}_{a.id}", a.display_name, a.category, a.extension,
                        f"_{mode}{a.filename_suffix}", a.producer, a.default_selected, a.description) for a in mode_artifacts)
                return results, artifacts
            work = run_spatial_coloc

        else:
            raise ValueError("未知分析模块。")
    except (ValueError, KeyError, TypeError) as exc:
        error = str(exc)
    return AnalysisTaskSpec(module_id, config, work, error)


def capture_method_spec(task_id: str, dataset: SpatialDataset, main_window: Any, sample_id: str,
                        *, cell_mode: bool = True, protein_mode: bool = False,
                        reuse_clustering: bool = True) -> AnalysisTaskSpec:
    """Explicit Method capture never depends on the currently displayed Method."""
    method = METHOD_BY_ID[task_id]
    spec = capture_module_spec(method.module_id, dataset, main_window, sample_id,
        cell_mode=cell_mode, protein_mode=protein_mode, method_id=method.method_id)
    if method.module_id == "interaction_network" and spec.preflight_error is None and reuse_clustering:
        from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
        source = main_window.kmeans_panel
        cached = source.current_result()
        if (cached is not None and source.analysis_config() == spec.config
                and input_token(source.dataset) == input_token(dataset)):
            consume = spec.consume
            def reuse(cancel: Event, progress: Progress) -> tuple[object, list[ExportArtifact]]:
                assert consume is not None
                return consume(cached, cancel, progress)
            spec = replace(spec, prerequisite=None, run=reuse)
    return replace(spec, method_id=method.method_id, batch_task_id=method.task_id)
