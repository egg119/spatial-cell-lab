"""Pure, GUI-independent numerical analyses."""

from spatial_protein_app.analysis.cell_density import CellDensityConfig, run_cell_density
from spatial_protein_app.analysis.clustering import KMeansConfig, run_kmeans
from spatial_protein_app.analysis.colocalization import ColocalizationConfig, run_colocalization
from spatial_protein_app.analysis.heatmap import (
    aggregate_expression_grid,
    create_point_expression_data,
)
from spatial_protein_app.analysis.interaction_network import RegionInteractionConfig, run_region_interaction_network
from spatial_protein_app.analysis.local_density import LocalDensityConfig, run_local_density
from spatial_protein_app.analysis.nearest_neighbor import NearestNeighborConfig, run_nearest_neighbor
from spatial_protein_app.analysis.neighborhood import NeighborhoodConfig, run_neighborhood
from spatial_protein_app.analysis.point_pattern import PointPatternConfig, run_point_pattern
from spatial_protein_app.analysis.populations import PopulationDefinition

__all__ = [
    "KMeansConfig",
    "CellDensityConfig",
    "ColocalizationConfig",
    "LocalDensityConfig",
    "RegionInteractionConfig",
    "NearestNeighborConfig",
    "NeighborhoodConfig",
    "PopulationDefinition",
    "PointPatternConfig",
    "aggregate_expression_grid",
    "create_point_expression_data",
    "run_kmeans",
    "run_region_interaction_network",
    "run_cell_density",
    "run_colocalization",
    "run_local_density",
    "run_nearest_neighbor",
    "run_neighborhood",
    "run_point_pattern",
]
