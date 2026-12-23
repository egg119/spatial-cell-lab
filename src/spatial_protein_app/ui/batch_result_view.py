"""Read-only Batch result pages built from frozen Results, never live parameters."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QScrollArea, QTabWidget, QVBoxLayout

from spatial_protein_app.ui.cpcf_panel import _CPCFScrollFigureButton
from spatial_protein_app.ui.figure_viewer import clone_figure
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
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
from spatial_protein_app.visualization.point_pattern_plots import build_point_pattern_figures
from spatial_protein_app.visualization.spatial_proximity_plots import build_nearest_neighbor_figures


def result_figures(task_id, result, dataset):
    if task_id == "colocalization.connections":
        return build_cell_connection_figures(result)
    if task_id == "colocalization.grid":
        return build_grid_cooccurrence_figures(result)
    if task_id == "point_pattern.cpcf":
        return build_cpcf_figures(result)
    if task_id == "point_pattern.local":
        return build_local_association_figures(result)
    if task_id == "point_pattern.ripley":
        return build_point_pattern_figures(result)
    if task_id in {"kmeans", "interaction_network"}:
        return build_neighborhood_interaction_figures(result,
            keys=CLUSTER_FIGURES if task_id == "kmeans" else NETWORK_FIGURES)
    if task_id == "cell_density":
        return build_kernel_density_figures(result)
    if task_id == "nearest_neighbor":
        return build_nearest_neighbor_figures(result)
    if task_id == "protein_expression":
        return {"expression": clone_figure(result.figure)}
    if task_id == "tumor_immune_boundary":
        from spatial_protein_app.ui.tumor_boundary_panel import TumorImmuneBoundaryPanel
        figures = TumorImmuneBoundaryPanel._build_figures(result, dataset)
        if result.parameters.get("ecm_available", True):
            from spatial_protein_app.visualization.tumor_boundary_plots import build_ecm_distance_histogram
            population = result.parameters.get("ecm_distance_display_population", result.parameters["selected_populations"][0])
            figures["ecm_distance_histogram"] = build_ecm_distance_histogram(result, population,
                log_x=result.parameters.get("ecm_distance_display_xscale") == "log")
        return figures
    from spatial_protein_app.ui.spatial_colocalization_panel import SpatialColocalizationIndexPanel
    from spatial_protein_app.visualization.protein_coenrichment_plots import (
        build_multi_protein_spatial_map,
        build_protein_coenrichment_heatmap,
    )
    figures = {}
    if "cell" in result:
        figures.update(SpatialColocalizationIndexPanel._build_figures(result["cell"], dataset))
    if "protein" in result:
        figures["protein"] = build_protein_coenrichment_heatmap(result["protein"])
        if result["protein"].spatial_score is not None:
            figures["spatial_score"] = build_multi_protein_spatial_map(result["protein"].spatial_score)
    return figures


def show_batch_result(parent, task_id, name, result, dataset):
    dialog = QDialog(parent)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.setWindowTitle(f"{name} — 批量结果（冻结参数）")
    tabs = QTabWidget()
    for key, figure in result_figures(task_id, result, dataset).items():
        plot = ResponsiveFigureWidget(button_type=_CPCFScrollFigureButton)
        plot.open_figure_button.explicit_title = name
        plot.set_figure(figure)
        # Preserve physical panel size for large CPCF matrices/density facets.
        plot.setMinimumHeight(max(480, round(figure.get_figheight() * 90)))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(plot)
        tabs.addTab(scroll, key)
    layout = QVBoxLayout(dialog)
    layout.addWidget(tabs)
    dialog.resize(1050, 780)
    dialog.show()
    return dialog
